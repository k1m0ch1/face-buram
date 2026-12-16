# Third-party notices

## PICO face detector model (`crates/buram-core/models/face.detector.bin`)
Cascade of pixel-intensity-comparison decision trees by Nenad Markuš et al.
(<https://github.com/nenadmarkus/pico>, paper arXiv:1305.4537), as packaged by
rostyq/pico-detect (<https://github.com/rostyq/pico-detect>, MIT,
Copyright (c) 2023 Rostyslav Bohomaz). The detection algorithm in `buram-core` is our own
re-implementation reading this binary format.

## YuNet face detector (`crates/buram-core/models/yunet.onnx`, `web/public/models/yunet.onnx`)
`face_detection_yunet_2023mar.onnx` from the OpenCV Model Zoo
(<https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>, MIT), a tiny CNN
by Wei Wu et al. / Shiqi Yu (libfacedetection, <https://github.com/ShiqiYu/libfacedetection>).
It is run by our own pure-Rust ONNX executor (`buram-core::onnx`). The CLI embeds it; the web app
downloads it only after the user agrees.
