import 'package:flutter/material.dart';

import 'src/classifier.dart';
import 'src/home_page.dart';
import 'src/lesion_model.dart';

void main() => runApp(const SkinLesionApp());

class SkinLesionApp extends StatelessWidget {
  const SkinLesionApp({super.key, this.loadModel = SkinClassifier.load, this.homeKey});

  /// Replaced by a fake in widget tests (ONNX Runtime only exists on the device).
  final Future<LesionModel> Function() loadModel;
  final Key? homeKey;

  @override
  Widget build(BuildContext context) {
    const seed = Color(0xFF1F6F78);
    return MaterialApp(
      title: 'Skin Lesion Classifier',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: seed)),
      darkTheme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: seed, brightness: Brightness.dark)),
      home: HomePage(key: homeKey, loadModel: loadModel),
    );
  }
}
