import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui';

import 'package:http/http.dart' as http;

// Editable API base URL constant.
// Default: USB phone via `adb reverse tcp:8000 tcp:8000` -> host PC backend.
// Wi-Fi/LAN phone: use PC LAN IP, e.g. 'http://10.230.78.147:8000'
// Android emulator: use 'http://10.0.2.2:8000'
const String kDefaultApiBaseUrl = 'http://127.0.0.1:8000';
const Duration kApiTimeout = Duration(seconds: 25);

class ApiService {
  ApiService({this.baseUrl = kDefaultApiBaseUrl});
  // Android emulator: http://10.0.2.2:8000
  // Real phone on same Wi-Fi/LAN: http://<PC-LAN-IP>:8000 (e.g. http://192.168.1.5:8000)
  // USB phone with adb reverse: http://127.0.0.1:8000
  String baseUrl;

  Uri _uri(String path) => Uri.parse('$baseUrl$path');

  Exception _timeoutError(Uri uri) =>
      Exception('Request timed out after ${kApiTimeout.inSeconds}s: $uri');

  Future<Map<String, dynamic>> health() async {
    final uri = _uri('/health');
    try {
      final r = await http.get(uri).timeout(kApiTimeout);
      _check(r, uri);
      return jsonDecode(r.body) as Map<String, dynamic>;
    } on TimeoutException {
      throw _timeoutError(uri);
    }
  }

  /// Multipart upload to POST /detect (backend expects field name: "image").
  Future<Map<String, dynamic>> detectImage({
    String? filePath,
    Uint8List? fileBytes,
    String? filename,
    String? cropHint,
    String? partHint,
    bool consentPilot = false,
    String deviceId = 'demo-device',
    Rect? focusRect,
  }) async {
    if ((filePath == null || filePath.isEmpty) && fileBytes == null) {
      throw ArgumentError('filePath or fileBytes is required');
    }
    final uri = _uri('/detect');
    final req = http.MultipartRequest('POST', uri);
    req.fields['device_id'] = deviceId;
    req.fields['consent_pilot'] = consentPilot.toString();
    if (cropHint != null && cropHint.trim().isNotEmpty) req.fields['crop_hint'] = cropHint.trim();
    if (partHint != null && partHint.trim().isNotEmpty) req.fields['part_hint'] = partHint.trim();
    if (focusRect != null) {
      final fx = focusRect.left.clamp(0.0, 1.0);
      final fy = focusRect.top.clamp(0.0, 1.0);
      final fw = focusRect.width.clamp(0.05, 1.0);
      final fh = focusRect.height.clamp(0.05, 1.0);
      req.fields['focus_x'] = fx.toStringAsFixed(4);
      req.fields['focus_y'] = fy.toStringAsFixed(4);
      req.fields['focus_w'] = fw.toStringAsFixed(4);
      req.fields['focus_h'] = fh.toStringAsFixed(4);
    }

    if (fileBytes != null) {
      req.files.add(http.MultipartFile.fromBytes(
        'image', // backend multipart field name
        fileBytes,
        filename: (filename == null || filename.isEmpty) ? 'scan.jpg' : filename,
      ));
    } else {
      req.files.add(await http.MultipartFile.fromPath('image', filePath!));
    }

    try {
      final streamed = await req.send().timeout(const Duration(seconds: 60));
      final body = await streamed.stream.bytesToString();
      if (streamed.statusCode >= 400) {
        throw Exception('Detect failed (${streamed.statusCode}) at $uri: $body');
      }
      final decoded = jsonDecode(body);
      if (decoded is! Map<String, dynamic>) {
        throw Exception('Unexpected detect response from $uri');
      }
      return decoded;
    } on TimeoutException {
      throw Exception('Request timed out after 60s: $uri');
    }
  }

  // Backward-compatible wrapper.
  Future<Map<String, dynamic>> detect(String imagePath, {String? cropHint, String? partHint, bool consentPilot = false, String deviceId = 'demo-device'}) {
    return detectImage(filePath: imagePath, cropHint: cropHint, partHint: partHint, consentPilot: consentPilot, deviceId: deviceId);
  }

  Future<Map<String, dynamic>> diagnosis(String id) async {
    final uri = _uri('/diagnosis/$id');
    try {
      final r = await http.get(uri).timeout(kApiTimeout);
      _check(r, uri);
      return jsonDecode(r.body) as Map<String, dynamic>;
    } on TimeoutException {
      throw _timeoutError(uri);
    }
  }

  Future<Map<String, dynamic>> treatment(String crop, String issue) async {
    final uri = _uri('/treatment/$crop/$issue');
    try {
      final r = await http.get(uri).timeout(kApiTimeout);
      _check(r, uri);
      return jsonDecode(r.body) as Map<String, dynamic>;
    } on TimeoutException {
      throw _timeoutError(uri);
    }
  }

  Future<Map<String, dynamic>> compare({required String treeId, required String baselineDiagnosisId, required String followupImagePath}) async {
    final uri = _uri('/followup/compare');
    final req = http.MultipartRequest('POST', uri);
    req.fields['tree_id'] = treeId;
    req.fields['baseline_diagnosis_id'] = baselineDiagnosisId;
    req.files.add(await http.MultipartFile.fromPath('followup_image', followupImagePath));
    try {
      final streamed = await req.send().timeout(const Duration(seconds: 60));
      final body = await streamed.stream.bytesToString();
      if (streamed.statusCode >= 400) throw Exception('Compare failed (${streamed.statusCode}) at $uri: $body');
      return jsonDecode(body) as Map<String, dynamic>;
    } on TimeoutException {
      throw Exception('Request timed out after 60s: $uri');
    }
  }

  Future<Map<String, dynamic>> createCaseCard(String diagnosisId, {String lang = 'en'}) async {
    final uri = _uri('/casecard');
    try {
      final r = await http.post(uri,
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'diagnosis_id': diagnosisId, 'language': lang})).timeout(kApiTimeout);
      _check(r, uri);
      return jsonDecode(r.body) as Map<String, dynamic>;
    } on TimeoutException {
      throw _timeoutError(uri);
    }
  }

  void _check(http.Response r, [Uri? uri]) {
    if (r.statusCode >= 400) {
      final at = uri == null ? '' : ' at $uri';
      throw Exception('HTTP ${r.statusCode}$at: ${r.body}');
    }
  }
}
