// Which reader this page is: real reading (/reader) or the dev view (/dev/reader) for testing
// features. The dev view posts to its own log and keeps its own browser state, so testing never
// reaches the evidence the learner model reads.
"use strict";

export const dev = location.pathname.startsWith("/dev/");
export const base = dev ? "/dev/reader" : "/reader";
export const stateKey = (name) => (dev ? `dev:reader:${name}` : `reader:${name}`);
