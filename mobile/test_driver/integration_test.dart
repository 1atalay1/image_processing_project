/// Driver for `flutter drive`, which can run the device tests with an APK built beforehand
/// (build_apk.ps1 -Command itest-apk, then -Command itest-run). Useful when there is little free memory.
library;

import 'package:integration_test/integration_test_driver.dart';

Future<void> main() => integrationDriver();
