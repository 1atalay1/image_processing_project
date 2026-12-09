/// The first check, before the classifier: is this a close-up of a skin lesion? (`domainshift/gate.py`, trained with
/// `colab_gate.ipynb`.) When it says no, the classifier is not run at all.
library;

import 'dart:convert';
import 'dart:typed_data';

/// gate_info.json.
class GateInfo {
  const GateInfo({
    required this.threshold,
    required this.onnxSha256,
    this.lesionAccepted,
    this.healthySkinRejected,
    this.objectsRejected,
  });

  final double threshold;
  final String onnxSha256;

  // measured on the test part when the gate was trained
  final double? lesionAccepted;
  final double? healthySkinRejected;
  final double? objectsRejected;

  factory GateInfo.parse(String text) {
    final json = jsonDecode(text) as Map<String, dynamic>;
    final summary = json['summary'] as Map<String, dynamic>? ?? const {};
    double? rate(String key) => (summary[key] as num?)?.toDouble();
    final threshold = (json['threshold'] as num).toDouble();
    if (!(threshold >= 0 && threshold <= 1)) throw const FormatException('gate threshold must be between 0 and 1');
    return GateInfo(
      threshold: threshold,
      onnxSha256: json['onnx_sha256'] as String,
      lesionAccepted: rate('lesion_accepted'),
      healthySkinRejected: rate('healthy_skin_rejected'),
      objectsRejected: rate('objects_rejected'),
    );
  }
}

/// gate_parity.json: a test image and the probability Python computed for it.
class GateParity {
  const GateParity(this.onnxSha256, this.pixels, this.probability);

  final String onnxSha256;
  final Uint8List pixels;
  final double probability;

  factory GateParity.parse(String text) {
    final json = jsonDecode(text) as Map<String, dynamic>;
    return GateParity(json['onnx_sha256'] as String, base64Decode(json['pixels_base64'] as String),
        (json['probability'] as num).toDouble());
  }
}

class GateDecision {
  const GateDecision(this.probability, this.threshold);

  final double probability; // that the photo shows a skin lesion
  final double threshold;

  bool get accepted => probability >= threshold; // false for NaN (a broken output)
}
