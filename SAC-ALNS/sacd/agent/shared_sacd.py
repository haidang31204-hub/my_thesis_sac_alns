"""
SharedSacdAgent (Atari version) is no longer used.

The original shared a Conv2d trunk between actor and critic for Atari images. For ALNS
the state is a vector (phi or [z || phi]) and the "shared encoder" is the frozen GAT
in the GAT/ package, outside actor/critic. Use sacd.agent.SacdAgent.
"""
raise ImportError("SharedSacdAgent was removed: use sacd.agent.SacdAgent "
                  "with --mode standalone or --mode frozen_gat")
