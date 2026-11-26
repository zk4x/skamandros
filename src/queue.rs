// Copyright (C) 2026 zk4x
// SPDX-License-Identifier: Apache-2.0

//! An OpenCL-shaped command queue and events over this device.
//!
//! The model is OpenCL's, the primitive underneath is the card's: a launch is
//! one generation written to a tile and one `ACK` read back
//! ([`crate::runtime::launch_begin`], [`crate::runtime::Pending`]), and the
//! dispatcher tile consumes generations from a command ring in its kernel
//! config block, one at a time, in the order the host filled them
//! (`firmware/src/corpus.rs`, `firmware/src/dispatch.rs`). So:
//!
//! - a [`CommandQueue`] is **in-order** and **deep**: an enqueue stages the
//!   next ring slot and returns, without waiting for an earlier launch;
//! - the depth is the device-wide ring's depth (`device::RING_DEPTH`, twenty-
//!   four slots); an enqueue with every slot still outstanding fails with
//!   [`ttStatus::TT_ERROR_QUEUE_FULL`] and a reason on stderr, never overwrites
//!   an argument array the card has not read;
//! - an [`Event`] is a started launch's [`Pending`] cells, waited for by
//!   [`Event::wait`] (idempotent: the `ACK` word and a slot's done word stay at
//!   their generation);
//! - a wait list is an order: every event in it is waited for before the launch
//!   is staged, because a wait list is a dependency the caller asked for;
//! - [`CommandQueue::finish`] is `clFinish`: it waits for every launch this
//!   queue started, in the order they were enqueued.
//!
//! [`UserEvent`] is `clCreateUserEvent`: a host-side dependency with no launch
//! behind it.

use std::sync::{Arc, Condvar, Mutex};

use crate::runtime;
use crate::status::ttStatus;

/// The state an event is in.
enum State {
    /// The launch is running: its generations, not yet acknowledged.
    Running(runtime::Pending),
    /// A host-side event, unset: no launch behind it.
    User,
    /// Every generation acknowledged, or the user event signalled.
    Complete,
    /// The launch failed; every wait reports the same status.
    Failed(ttStatus),
}

struct Inner {
    state: Mutex<State>,
    /// The user event's condition variable: a `UserEvent` has no launch, so its
    /// waits block here until [`UserEvent::set_status`] is called.
    signal: Condvar,
    id: u64,
}

/// An event: what a launch's completion is waited on, or a host-side signal.
#[derive(Clone)]
pub struct Event {
    inner: Arc<Inner>,
}

impl Event {
    fn running(id: u64, pending: runtime::Pending) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State::Running(pending)),
                signal: Condvar::new(),
                id,
            }),
        }
    }

    /// A `clCreateUserEvent`: unset until [`Event::set_status`].
    #[must_use]
    pub fn user(id: u64) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State::User),
                signal: Condvar::new(),
                id,
            }),
        }
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.inner.id
    }

    /// `clWaitForEvents` for one event. Idempotent and safe from several
    /// threads: the first waiter runs the generations, the rest see `Complete`.
    pub fn wait(&self) -> Result<(), ttStatus> {
        // The pending is cloned out of the lock: waiting takes the device lock,
        // and a guard held across it would deadlock the next enqueue.
        let pending = {
            let state = self.state();
            match &*state {
                State::Running(pending) => Some(pending.clone()),
                _ => None,
            }
        };
        if let Some(pending) = pending {
            let result = runtime::await_pending(&pending);
            let mut state = self.state();
            *state = match result {
                Ok(()) => State::Complete,
                Err(status) => State::Failed(status),
            };
        }
        match &*self.state() {
            State::Complete => Ok(()),
            State::Running(_) => Ok(()),
            // `clWaitForEvents` on an unset user event blocks until the host
            // signals it, which is what a user event is for: a dependency
            // established by another thread.
            State::User => {
                let mut state = self.state();
                while matches!(&*state, State::User) {
                    state = self
                        .inner
                        .signal
                        .wait(state)
                        .expect("the event has no panicking holder");
                }
                drop(state);
                self.wait()
            }
            State::Failed(status) => Err(*status),
        }
    }

    /// `clGetEventInfo(CL_EVENT_COMMAND_EXECUTION_STATUS)`: complete reads the
    /// card once, so a poll does not wait.
    pub fn is_complete(&self) -> Result<bool, ttStatus> {
        let pending = {
            let state = self.state();
            match &*state {
                State::Running(pending) => Some(pending.clone()),
                _ => None,
            }
        };
        if let Some(pending) = pending {
            if runtime::pending_complete(&pending)? {
                *self.state() = State::Complete;
            }
        }
        Ok(matches!(&*self.state(), State::Complete))
    }

    /// `clSetUserEventStatus` with `CL_COMPLETE`: a user event is signalled.
    pub fn set_complete(&self) {
        *self.state() = State::Complete;
        self.inner.signal.notify_all();
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.inner
            .state
            .lock()
            .expect("the event has no panicking holder")
    }
}

/// A `cl_command_queue`: in-order, as deep as the ring.
pub struct CommandQueue {
    state: Mutex<QueueState>,
}

struct QueueState {
    /// Every launch this queue started and nobody has waited for yet, in
    /// enqueue order.
    outstanding: Vec<Event>,
    next_id: u64,
}

impl CommandQueue {
    /// `clCreateCommandQueue`: the device is opened by the first use, as every
    /// other entry point does.
    pub fn new() -> Result<Self, ttStatus> {
        runtime::init()?;
        Ok(Self {
            state: Mutex::new(QueueState {
                outstanding: Vec::new(),
                next_id: 1,
            }),
        })
    }

    /// `clEnqueueNDRangeKernel`: stage and start `module` after `wait`, and
    /// return its event. The queue's earlier launches are not waited for: each
    /// one fills its own ring slot (`runtime::dispatch_launch`), and the card
    /// consumes them in order. An enqueue with every slot still outstanding is
    /// refused with [`ttStatus::TT_ERROR_QUEUE_FULL`].
    pub fn enqueue_launch(
        &self,
        module: &crate::module::Module,
        params: &[u64],
        wait: &[Event],
    ) -> Result<Event, ttStatus> {
        for event in wait {
            event.wait()?;
        }
        let pending = runtime::launch_begin(module, params)?;
        let id = {
            let mut state = self
                .state
                .lock()
                .expect("the queue has no panicking holder");
            let id = state.next_id;
            state.next_id += 1;
            id
        };
        let event = Event::running(id, pending);
        self.state
            .lock()
            .expect("the queue has no panicking holder")
            .outstanding
            .push(event.clone());
        Ok(event)
    }

    /// `clFinish`: wait for everything this queue has started, in order.
    pub fn finish(&self) -> Result<(), ttStatus> {
        let outstanding = {
            let mut state = self
                .state
                .lock()
                .expect("the queue has no panicking holder");
            std::mem::take(&mut state.outstanding)
        };
        for event in outstanding {
            event.wait()?;
        }
        Ok(())
    }
}
