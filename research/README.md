# Support code used by the measured workers

The SimLingo binding imports `feature_urgency/extract_features.py` to construct the original driving input and `inference_overlap/three_channel.py` to move its tensors. MindDrive imports the state and comparison helpers in `inference_overlap/experiment_utils.py`. The remaining files supply dependencies of the recorded measurement workers, including CUDA graph and stream instrumentation. Their directory names match the paths used by those workers.

For experiment entry points, use the [hardware guide](../artifact/HARDWARE.md). The [current optimizer and runtime](../overdrive/README.md) live in the OverDrive package.
