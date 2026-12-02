# Adapter and boundary-check contract

The implementation preserves three immutable backend identities and routes all of them to the same timed 2048-row output pair. A separate C++ pair supplies the full-row reference.

The measured-output check compares the 2048 active rows exactly. The additional 512-row prefix validation checks the remaining 1536 rows against the reference to catch tail mutation. Every output slot also has one BF16 sentinel row with bits `0x3f80`; all guard rows are checked after measurement and validation replay. The guard is adjacent to each slot's active output view and supplements the exact output checks; it is not a sanitizer.

The adapter contract also checks stable source hashes, pointer identities, alias roles, captured graph output addresses, and separate timed/reference allocation groups. CPU checks establish only these declared contracts. Actual graph capture, numerical behavior, and guard preservation require the positive H100 pilot.
