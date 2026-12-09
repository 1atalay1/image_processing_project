/// What the screen needs from a model; the app uses [SkinClassifier], widget tests use a fake.
library;

import 'dart:typed_data';

import 'classifier.dart';
import 'gate.dart';
import 'model_info.dart';

abstract interface class LesionModel {
  ModelInfo get info;

  /// The lesion gate that screens photos first, or null if the app has none.
  GateInfo? get gate;

  /// "Is this a skin lesion photo?" before [predict]; null when there is no gate.
  Future<GateDecision?> screen(Uint8List rgb);

  Future<Prediction> predict(Uint8List rgb);

  Future<SelfCheck> selfCheck();

  Future<void> close();
}
