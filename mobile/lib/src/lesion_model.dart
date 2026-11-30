/// What the screen needs from a model; the app uses [SkinClassifier], widget tests use a fake.
library;

import 'dart:typed_data';

import 'classifier.dart';
import 'model_info.dart';

abstract interface class LesionModel {
  ModelInfo get info;

  Future<Prediction> predict(Uint8List rgb);

  Future<SelfCheck> selfCheck();

  Future<void> close();
}
