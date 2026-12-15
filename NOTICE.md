# Third-party notices

## PICO face detector model (`crates/buram-core/models/face.detector.bin`)
Cascade of pixel-intensity-comparison decision trees by Nenad Markuš et al.
(<https://github.com/nenadmarkus/pico>, paper arXiv:1305.4537), as packaged by
rostyq/pico-detect (<https://github.com/rostyq/pico-detect>, MIT,
Copyright (c) 2023 Rostyslav Bohomaz). The detection algorithm in `buram-core` is our own
re-implementation reading this binary format.
