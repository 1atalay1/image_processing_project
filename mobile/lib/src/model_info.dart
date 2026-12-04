/// The model card (`model_info.json`) and the parity test (`parity.json`) written by `domainshift/export.py`.
library;

import 'dart:convert';
import 'dart:typed_data';

import 'ood.dart';

class SkinClass {
  const SkinClass(this.code, this.name, this.category);

  final String code; // AK, BCC, MEL, NV, SCC, BKL
  final String name;
  final String category; // benign | pre-cancerous | cancer
}

/// Cross-validated performance of the model's training recipe on PAD-UFES-20.
class RecipeEvaluation {
  const RecipeEvaluation({
    required this.balancedAccuracy,
    required this.ciLow,
    required this.ciHigh,
    required this.recall,
    this.nImages,
  });

  final double balancedAccuracy;
  final double ciLow;
  final double ciHigh;
  final Map<String, double> recall;
  final int? nImages;

  static RecipeEvaluation? fromJson(Map<String, dynamic>? json) {
    if (json == null) return null;
    final ci = (json['balanced_accuracy_ci95'] as List).cast<num>();
    return RecipeEvaluation(
      balancedAccuracy: (json['balanced_accuracy'] as num).toDouble(),
      ciLow: ci[0].toDouble(),
      ciHigh: ci[1].toDouble(),
      recall: (json['recall'] as Map<String, dynamic>).map((k, v) => MapEntry(k, (v as num).toDouble())),
      nImages: (json['n_images'] as num?)?.toInt(),
    );
  }
}

class ModelInfo {
  const ModelInfo({
    required this.placeholder,
    required this.recipeLabel,
    required this.arch,
    required this.inputSize,
    required this.classes,
    required this.onnxSha256,
    this.evaluation,
    this.exported,
    this.ood,
  });

  final bool placeholder;
  final String recipeLabel;
  final String arch;
  final int inputSize;
  final List<SkinClass> classes;
  final String onnxSha256;
  final RecipeEvaluation? evaluation;
  final String? exported;

  /// Threshold for rejecting photos that are not skin lesions; null for models that were never calibrated.
  final OodConfig? ood;

  factory ModelInfo.parse(String text) {
    final json = jsonDecode(text) as Map<String, dynamic>;
    final shape = ((json['input'] as Map<String, dynamic>)['shape'] as List).cast<num>();
    return ModelInfo(
      placeholder: json['placeholder'] as bool? ?? false,
      recipeLabel: json['recipe_label'] as String? ?? 'unnamed model',
      arch: json['arch'] as String? ?? 'unknown',
      inputSize: shape[1].toInt(),
      classes: [
        for (final c in (json['classes'] as List).cast<Map<String, dynamic>>())
          SkinClass(c['code'] as String, c['name'] as String, c['category'] as String),
      ],
      onnxSha256: json['onnx_sha256'] as String,
      evaluation: RecipeEvaluation.fromJson(json['evaluation'] as Map<String, dynamic>?),
      exported: json['exported'] as String?,
      ood: OodConfig.fromJson(json['ood'] as Map<String, dynamic>?),
    );
  }
}

/// A test input and the outputs that the exported model produced in Python.
class ParityCase {
  const ParityCase(this.onnxSha256, this.pixels, this.probabilities, this.cam, [this.logits]);

  final String onnxSha256;
  final Uint8List pixels;
  final List<double> probabilities;
  final List<double> cam;
  final List<double>? logits; // models exported before the logits output have none

  factory ParityCase.parse(String text) {
    final json = jsonDecode(text) as Map<String, dynamic>;
    List<double> numbers(String key) => [for (final v in json[key] as List) (v as num).toDouble()];
    return ParityCase(
      json['onnx_sha256'] as String,
      base64Decode(json['pixels_base64'] as String),
      numbers('probabilities'),
      numbers('cam'),
      json['logits'] == null ? null : numbers('logits'),
    );
  }
}
