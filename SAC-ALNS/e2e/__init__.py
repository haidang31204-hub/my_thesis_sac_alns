"""
DSAC + GAT trained end-to-end (additional experiment, docs/gat.md section 8).

Difference from frozen_gat: the GAT encoder (initialised from the pretrained checkpoint) keeps training on the
critic gradient; the actor uses a detached z (as in SAC-AE / DrQ). GAT/ and sacd/ are not modified, only imported.
After training, the encoder is exported in the GAT checkpoint format, so sacd.evaluate can reuse it.
"""
