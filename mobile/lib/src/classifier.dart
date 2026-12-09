/// Runs the exported ONNX model on the phone with ONNX Runtime. Nothing is sent over the network.
library;

import 'dart:io';
import 'dart:math' as math;

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:path_provider/path_provider.dart';

import 'gate.dart';
import 'lesion_model.dart';
import 'model_info.dart';

const modelAssetDir = 'assets/model';

/// The app was built without the exported model files.
class ModelNotBundled implements Exception {
  const ModelNotBundled();
}

class Prediction {
  const Prediction(this.probabilities, this.cam, this.camHeight, this.camWidth, this.inferenceTime, {this.logits});

  final Float32List probabilities; // one per class, in the order of ModelInfo.classes
  final Float32List cam; // [classes, camHeight, camWidth], flattened
  final int camHeight;
  final int camWidth;
  final Duration inferenceTime;
  final Float32List? logits; // scores before the softmax; null if the model file has no "logits" output

  /// Index of the highest-scoring class.
  int get top {
    var best = 0;
    for (var i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > probabilities[best]) best = i;
    }
    return best;
  }
}

class SelfCheck {
  const SelfCheck(this.passed, this.detail);

  final bool passed;
  final String detail;
}

String _digest(Uint8List bytes) => sha256.convert(bytes).toString();

/// ONNX Runtime needs a file. Its name contains the hash of the content, so an updated app never reuses an old model
/// that an earlier version left on the phone.
Future<File> _extract(Uint8List bytes, String digest, String prefix) async {
  final dir = await getApplicationSupportDirectory();
  final file = File('${dir.path}/${prefix}_${digest.substring(0, 16)}.onnx');
  if (await file.exists() && await file.length() == bytes.length) return file;
  await for (final entry in dir.list()) {
    final name = entry.uri.pathSegments.last;
    if (entry is File && name.startsWith('${prefix}_') && name.endsWith('.onnx')) await entry.delete();
  }
  final part = File('${file.path}.part');
  await part.writeAsBytes(bytes, flush: true);
  return part.rename(file.path);
}

/// The lesion gate's ONNX session (optional: only in builds that contain gate_info.json).
class _Gate {
  _Gate(this.info, this.fileSha256, this.parity, this.session);

  final GateInfo info;
  final String fileSha256;
  final GateParity parity;
  final OrtSession session;

  static Future<_Gate?> load() async {
    final String infoText;
    try {
      infoText = await rootBundle.loadString('$modelAssetDir/gate_info.json');
    } on FlutterError {
      return null; // built without a gate
    }
    final parity = GateParity.parse(await rootBundle.loadString('$modelAssetDir/gate_parity.json'));
    final data = await rootBundle.load('$modelAssetDir/gate.onnx');
    final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    final digest = await compute(_digest, bytes);
    final file = await _extract(bytes, digest, 'gate');
    return _Gate(GateInfo.parse(infoText), digest, parity, await OnnxRuntime().createSession(file.path));
  }

  Future<double> probability(Uint8List rgb, int size) async {
    final input = await OrtValue.fromList(rgb, [1, size, size, 3]);
    var outputs = <String, OrtValue>{};
    try {
      outputs = await session.run({'pixels': input});
      final values = await outputs['lesion_probability']!.asFlattenedList();
      return (values.first as num).toDouble();
    } finally {
      await input.dispose();
      for (final value in outputs.values) {
        await value.dispose();
      }
    }
  }

  /// Null if the gate on this phone reproduces Python, otherwise what is wrong.
  Future<String?> failure(int size) async {
    if (parity.onnxSha256 != fileSha256 || info.onnxSha256 != fileSha256) {
      return 'gate_info.json or gate_parity.json belongs to a different gate file';
    }
    final p = await probability(parity.pixels, size);
    return (p - parity.probability).abs() < 2e-3 ? null : 'the lesion gate does not reproduce the Python output';
  }
}

class SkinClassifier implements LesionModel {
  SkinClassifier._(this.info, this.fileSha256, this._parity, this._session, this._gate);

  @override
  final ModelInfo info;
  final String fileSha256;
  final ParityCase _parity;
  final OrtSession _session;
  final _Gate? _gate;

  @override
  GateInfo? get gate => _gate?.info;

  static Future<SkinClassifier> load() async {
    final String infoText, parityText;
    final ByteData data;
    try {
      infoText = await rootBundle.loadString('$modelAssetDir/model_info.json');
      parityText = await rootBundle.loadString('$modelAssetDir/parity.json');
      data = await rootBundle.load('$modelAssetDir/skin_lesion.onnx');
    } on FlutterError {
      throw const ModelNotBundled();
    }
    final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    final digest = await compute(_digest, bytes);
    final file = await _extract(bytes, digest, 'model');
    final session = await OnnxRuntime().createSession(file.path);
    return SkinClassifier._(
        ModelInfo.parse(infoText), digest, ParityCase.parse(parityText), session, await _Gate.load());
  }

  @override
  Future<GateDecision?> screen(Uint8List rgb) async {
    final gate = _gate;
    if (gate == null) return null;
    return GateDecision(await gate.probability(rgb, info.inputSize), gate.info.threshold);
  }

  /// [rgb]: the prepared image, inputSize × inputSize × 3 bytes.
  @override
  Future<Prediction> predict(Uint8List rgb) async {
    final size = info.inputSize;
    if (rgb.length != size * size * 3) {
      throw ArgumentError('expected ${size * size * 3} bytes, got ${rgb.length}');
    }
    final input = await OrtValue.fromList(rgb, [1, size, size, 3]);
    var outputs = <String, OrtValue>{};
    try {
      final watch = Stopwatch()..start();
      outputs = await _session.run({'pixels': input});
      watch.stop();
      final cam = outputs['cam']!;
      final logits = outputs['logits'];
      return Prediction(
        await _floats(outputs['probabilities']!),
        await _floats(cam),
        cam.shape[2],
        cam.shape[3],
        watch.elapsed,
        logits: logits == null ? null : await _floats(logits),
      );
    } finally {
      await input.dispose();
      for (final value in outputs.values) {
        await value.dispose();
      }
    }
  }

  static Future<Float32List> _floats(OrtValue value) async {
    final list = await value.asFlattenedList();
    return Float32List.fromList([for (final v in list) (v as num).toDouble()]);
  }

  /// Runs the parity input and compares with the values computed in Python for this exact model file.
  @override
  Future<SelfCheck> selfCheck() async {
    if (_parity.onnxSha256 != fileSha256 || info.onnxSha256 != fileSha256) {
      return const SelfCheck(false, 'model_info.json or parity.json belongs to a different model file');
    }
    final result = await predict(_parity.pixels);
    if (result.probabilities.length != _parity.probabilities.length || result.cam.length != _parity.cam.length) {
      return const SelfCheck(false, 'output shapes differ from the Python export');
    }
    var probabilityError = 0.0;
    for (var i = 0; i < result.probabilities.length; i++) {
      probabilityError = math.max(probabilityError, (result.probabilities[i] - _parity.probabilities[i]).abs());
    }
    final camScale = _parity.cam.fold(1.0, (m, v) => math.max(m, v.abs()));
    var camError = 0.0;
    for (var i = 0; i < result.cam.length; i++) {
      camError = math.max(camError, (result.cam[i] - _parity.cam[i]).abs() / camScale);
    }
    final ood = info.ood;
    if (ood != null) {
      if (ood.onnxSha256 != null && ood.onnxSha256 != fileSha256) {
        return const SelfCheck(false, 'the photo-rejection threshold was calibrated for a different model file');
      }
      if (result.logits == null) return const SelfCheck(false, 'the model file has no logits output');
    }
    var logitError = 0.0;
    final expectedLogits = _parity.logits;
    final logits = result.logits;
    if (expectedLogits != null && logits != null) {
      if (logits.length != expectedLogits.length) return const SelfCheck(false, 'logits shape differs from Python');
      final scale = expectedLogits.fold(1.0, (m, v) => math.max(m, v.abs()));
      for (var i = 0; i < logits.length; i++) {
        logitError = math.max(logitError, (logits[i] - expectedLogits[i]).abs() / scale);
      }
    }
    final passed = probabilityError < 2e-3 && camError < 2e-2 && logitError < 2e-3;
    final gateFailure = await _gate?.failure(info.inputSize);
    if (gateFailure != null) return SelfCheck(false, gateFailure);
    return SelfCheck(passed, 'largest probability difference to Python: ${probabilityError.toStringAsExponential(1)}');
  }

  @override
  Future<void> close() async {
    await _session.close();
    await _gate?.session.close();
  }
}
