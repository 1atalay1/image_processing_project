# ONNX Runtime is called through JNI; keep it when R8 shrinks release builds (flutter_onnxruntime README)
-keep class ai.onnxruntime.** { *; }
