import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:skin_lesion_app/src/gate.dart';

void main() {
  test('reads gate_info.json and gate_parity.json as gate.py writes them', () {
    final info = GateInfo.parse(jsonEncode({
      'threshold': 0.31,
      'onnx_sha256': 'abc',
      'summary': {'lesion_accepted': 0.98, 'healthy_skin_rejected': 0.96, 'objects_rejected': 0.99,
        'unseen_rejected': 0.9},
    }));
    expect(info.threshold, 0.31);
    expect(info.healthySkinRejected, 0.96);
    final parity = GateParity.parse(jsonEncode({'onnx_sha256': 'abc', 'pixels_base64': base64Encode([1, 2, 3]),
      'probability': 0.75}));
    expect(parity.pixels, [1, 2, 3]);
    expect(parity.probability, 0.75);
    expect(() => GateInfo.parse(jsonEncode({'threshold': 3.0, 'onnx_sha256': 'a'})), throwsFormatException);
  });

  test('accepts at or above the threshold and never a broken output', () {
    expect(const GateDecision(0.31, 0.31).accepted, isTrue);
    expect(const GateDecision(0.3, 0.31).accepted, isFalse);
    expect(const GateDecision(double.nan, 0.0).accepted, isFalse);
  });
}
