import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../l10n/strings.dart';
import '../services/api_service.dart';
import '../widgets/focus_frame.dart';
import 'result_treatment_screen.dart';

const Set<String> _kKnownCrops = {
  'arecanut',
  'coconut',
  'black_pepper',
  'banana',
  'other',
};

String? _displayCrop(Map<String, dynamic>? stage1, Map<String, dynamic>? stage2) {
  final cid = stage2?['condition_id'];
  if (cid is String && cid.isNotEmpty && (cid.contains(':') || cid.startsWith('other:'))) {
    final crop = cid.split(':').first.trim();
    if (_kKnownCrops.contains(crop)) return crop;
  }
  final s1 = stage1?['crop'];
  return s1 is String && s1.isNotEmpty ? s1 : null;
}

String? _displayPart(Map<String, dynamic>? stage1, Map<String, dynamic>? stage2) {
  const partMap = <String, String>{
    'stem': 'stem',
    'root': 'root',
    'leaf': 'leaf',
    'crown': 'crown',
    'nut': 'nut',
    'berry': 'berry',
    'tree': 'tree',
  };
  final cid = stage2?['condition_id'];
  if (cid is String && cid.contains(':')) {
    final suffix = cid.split(':').skip(1).join(':').toLowerCase();
    // match by key presence as token (handles e.g. stem_bleeding, healthy_leaf, root_wilt)
    for (final entry in partMap.entries) {
      if (suffix == entry.key ||
          suffix.startsWith('${entry.key}_') ||
          suffix.endsWith('_${entry.key}') ||
          suffix.contains('_${entry.key}_')) {
        return entry.value;
      }
    }
    // direct key match (e.g. "stem")
    if (partMap.containsKey(suffix)) return partMap[suffix];
  }
  final s1 = stage1?['part'];
  return s1 is String && s1.isNotEmpty ? s1 : null;
}

class ScanScreen extends StatefulWidget {
  const ScanScreen({super.key, required this.lang, required this.api});
  final String lang;
  final ApiService api;
  @override
  State<ScanScreen> createState() => _ScanScreenState();
}

class _ScanScreenState extends State<ScanScreen> {
  final _picker = ImagePicker();
  final cropCtrl = TextEditingController();
  final partCtrl = TextEditingController();

  static const Rect _defaultFocusRect = Rect.fromLTWH(0.2, 0.2, 0.6, 0.6);
  Rect _focusRect = _defaultFocusRect;
  bool _focusDragging = false;

  XFile? _image;
  Uint8List? _imageBytes;
  Size? _imagePixelSize;
  bool _loading = false;
  bool consent = false;
  String status = 'Ready. Take a photo or pick from gallery.';
  Map<String, dynamic>? _detectResult;
  String? _error;

  @override
  void dispose() {
    cropCtrl.dispose();
    partCtrl.dispose();
    super.dispose();
  }

  Future<Size?> _decodeImageSize(Uint8List bytes) async {
    try {
      final codec = await ui.instantiateImageCodec(bytes);
      final frame = await codec.getNextFrame();
      return Size(frame.image.width.toDouble(), frame.image.height.toDouble());
    } catch (_) {
      return null;
    }
  }

  Future<void> _pick(ImageSource source) async {
    try {
      final picked = await _picker.pickImage(
        source: source,
        imageQuality: 75,
        maxWidth: 1280,
        maxHeight: 1280,
      );
      if (picked == null) return; // user cancelled
      final bytes = await picked.readAsBytes();
      final decodedSize = await _decodeImageSize(bytes);
      if (!mounted) return;
      setState(() {
        _image = picked;
        _imageBytes = bytes;
        _imagePixelSize = decodedSize;
        _detectResult = null;
        _error = null;
        status = 'Image selected (${(bytes.length / 1024).toStringAsFixed(0)} KB). Tap "Analyze / Confirm" to send for detection.';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = 'Could not pick image: $e';
        status = 'Image pick failed.';
      });
    }
  }

  Future<void> _analyze() async {
    final img = _image;
    if (img == null) {
      setState(() => _error = 'Please take a photo or pick an image first.');
      return;
    }
    setState(() {
      _loading = true;
      _error = null;
      status = 'Uploading image and detecting...';
    });
    try {
      final res = await widget.api.detectImage(
        filePath: kIsWeb ? null : img.path,
        fileBytes: kIsWeb ? _imageBytes : null,
        filename: img.name,
        cropHint: cropCtrl.text.trim().isEmpty ? null : cropCtrl.text.trim(),
        partHint: partCtrl.text.trim().isEmpty ? null : partCtrl.text.trim(),
        consentPilot: consent,
        focusRect: _focusRect,
      );
      if (!mounted) return;
      final isNotPlant = res['status'] == 'not_a_plant' || res['is_plant'] == false;
      final isNonTarget = res['status'] == 'non_target' || res['is_target_crop'] == false;
      setState(() {
        _detectResult = res;
        status = isNotPlant
            ? (res['message']?.toString() ?? 'No plant detected. Please scan a plant part.')
            : (isNonTarget
                ? 'Non-target plant/tree detected. No disease treatment will be shown.'
                : 'Detection complete. Review result, then open treatment.');
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = e.toString();
        status = 'Detection failed.';
      });
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _openResult() async {
    final det = _detectResult;
    if (det == null) return;
    final diagId = (det['diagnosis_id'] ?? '').toString();
    if (diagId.isEmpty) {
      setState(() => _error = 'Missing diagnosis_id in response.');
      return;
    }
    setState(() {
      _loading = true;
      _error = null;
      status = 'Loading diagnosis & treatment...';
    });
    try {
      final full = await widget.api.diagnosis(diagId);
      if (!mounted) return;
      final diagnosis = (full['diagnosis'] as Map?)?.cast<String, dynamic>() ?? <String, dynamic>{};
      final treatment = (full['treatment'] as Map?)?.cast<String, dynamic>() ?? <String, dynamic>{'steps': <dynamic>[]};
      await Navigator.of(context).push(
        MaterialPageRoute(
          builder: (_) => ResultTreatmentScreen(
            lang: widget.lang,
            diagnosis: diagnosis,
            treatment: treatment,
          ),
        ),
      );
      if (!mounted) return;
      setState(() => status = 'Opened result. You can scan another image.');
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = e.toString();
        status = 'Could not load result.';
      });
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    String t(String k) => L10n.s(widget.lang, k);
    final det = _detectResult;
    final stage1 = (det?['stage1'] as Map?)?.cast<String, dynamic>();
    final stage2 = (det?['stage2'] as Map?)?.cast<String, dynamic>();
    final isLowConfidence = det != null && det['status'] == 'low_confidence';
    final displayCrop = _displayCrop(stage1, stage2) ?? '?';
    final displayPart = _displayPart(stage1, stage2) ?? '?';

    // Top-candidate guess widgets (unconfirmed) for low_confidence results.
    final List<Widget> lowConfidenceGuessWidgets = <Widget>[];
    if (isLowConfidence) {
      final topCands = (det['top_candidates'] as List?) ?? <dynamic>[];
      for (final c in topCands.take(3)) {
        final m = (c as Map).cast<String, dynamic>();
        final name = (m['condition_name'] ?? m['condition_id'] ?? 'Unknown').toString();
        final conf = ((m['confidence'] as num?)?.toDouble() ?? 0.0) * 100.0;
        lowConfidenceGuessWidgets.add(
          Padding(
            padding: const EdgeInsets.only(bottom: 4),
            child: Text('• $name — ${conf.toStringAsFixed(1)}% (unconfirmed)'),
          ),
        );
      }
    }

    return ListView(
      padding: const EdgeInsets.all(16),
      physics: _focusDragging
          ? const NeverScrollableScrollPhysics()
          : const AlwaysScrollableScrollPhysics(),
      children: [
        Text(t('home_sub'), style: Theme.of(context).textTheme.titleMedium),
        const SizedBox(height: 12),
        AspectRatio(
          aspectRatio: 1,
          child: LayoutBuilder(
            builder: (context, constraints) {
              final containerSize = Size(constraints.maxWidth, constraints.maxHeight);
              final hasImage = _imageBytes != null || (_image != null && !kIsWeb);
              Rect imageRect = Offset.zero & containerSize;
              if (hasImage && _imagePixelSize != null && _imagePixelSize!.width > 0 && _imagePixelSize!.height > 0) {
                final fitted = applyBoxFit(BoxFit.contain, _imagePixelSize!, containerSize);
                final dest = fitted.destination;
                final offset = Offset(
                  (containerSize.width - dest.width) / 2,
                  (containerSize.height - dest.height) / 2,
                );
                imageRect = offset & dest;
              }
              return Stack(
                fit: StackFit.expand,
                children: [
                  Container(
                    color: Colors.black87,
                    child: _imageBytes != null
                        ? Image.memory(_imageBytes!, fit: BoxFit.contain)
                        : (_image != null && !kIsWeb
                            ? Image.file(File(_image!.path), fit: BoxFit.contain)
                            : const Center(child: Icon(Icons.center_focus_strong, size: 72, color: Colors.green))),
                  ),
                  Positioned(
                    left: imageRect.left,
                    top: imageRect.top,
                    width: imageRect.width,
                    height: imageRect.height,
                    child: FocusFrameOverlay(
                      rect: _focusRect,
                      onChanged: (r) => setState(() => _focusRect = r),
                      onActiveChanged: (v) {
                        if (_focusDragging == v) return;
                        setState(() => _focusDragging = v);
                      },
                    ),
                  ),
                  if (_loading)
                    const ColoredBox(
                      color: Color(0x55000000),
                      child: Center(child: CircularProgressIndicator()),
                    ),
                ],
              );
            },
          ),
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            Expanded(child: Text(t('focus_hint'))),
            TextButton.icon(
              onPressed: _loading
                  ? null
                  : () => setState(() => _focusRect = _defaultFocusRect),
              icon: const Icon(Icons.refresh, size: 18),
              label: const Text('Reset focus'),
            ),
          ],
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            Expanded(
              child: OutlinedButton.icon(
                onPressed: _loading ? null : () => _pick(ImageSource.camera),
                icon: const Icon(Icons.photo_camera),
                label: const Text('Take Photo'),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: OutlinedButton.icon(
                onPressed: _loading ? null : () => _pick(ImageSource.gallery),
                icon: const Icon(Icons.photo_library),
                label: const Text('Pick Gallery'),
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),
        Row(
          children: [
            Expanded(
              child: TextField(
                controller: cropCtrl,
                decoration: const InputDecoration(labelText: 'Crop hint (arecanut/coconut/black_pepper/banana)'),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: TextField(
                controller: partCtrl,
                decoration: const InputDecoration(labelText: 'Part hint (leaf/nut/berry/stem...)'),
              ),
            ),
          ],
        ),
        CheckboxListTile(
          value: consent,
          onChanged: _loading ? null : (v) => setState(() => consent = v ?? false),
          title: Text(t('consent')),
          controlAffinity: ListTileControlAffinity.leading,
          contentPadding: EdgeInsets.zero,
        ),
        FilledButton.icon(
          onPressed: (_loading || _image == null) ? null : _analyze,
          icon: const Icon(Icons.science),
          label: Text(_loading ? 'Working...' : 'Analyze / Confirm (POST /detect)'),
        ),
        const SizedBox(height: 8),
        Text(status),
        if (_error != null) ...[
          const SizedBox(height: 8),
          Text(_error!, style: const TextStyle(color: Colors.red)),
        ],
        if (det != null) ...[
          const Divider(),
          if (det['status'] == 'not_a_plant' || det['is_plant'] == false) ...[
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Colors.amber.shade100,
                border: Border.all(color: Colors.amber.shade800),
                borderRadius: BorderRadius.circular(8),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(Icons.warning_amber_rounded, color: Colors.amber.shade900),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      (det['message'] ?? 'No plant detected in the focus box. Please point the camera at a leaf, nut, stem, or fruit.').toString(),
                      style: TextStyle(color: Colors.amber.shade900, fontWeight: FontWeight.w600),
                    ),
                  ),
                ],
              ),
            ),
          ] else ...[
            if (isLowConfidence) ...[
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: Colors.orange.shade100,
                  border: Border.all(color: Colors.orange.shade800),
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.warning_amber_rounded, color: Colors.orange.shade900),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Uncertain / Low Confidence',
                            style: TextStyle(color: Colors.orange.shade900, fontWeight: FontWeight.w800),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            (det['warning'] ?? 'Low confidence. Do NOT treat as confirmed diagnosis.').toString(),
                            style: TextStyle(color: Colors.orange.shade900),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              Text(
                'Top guesses (unconfirmed):',
                style: TextStyle(fontWeight: FontWeight.w700, color: Colors.orange.shade900),
              ),
              const SizedBox(height: 6),
              ...lowConfidenceGuessWidgets,
            ] else ...[
              Text(
                '${t('detected')}: $displayCrop / $displayPart (${t('confirm_analyze')})',
                style: const TextStyle(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 8),
              Text(
                '${t('result')}: ${stage2?['condition_name'] ?? 'Unknown'} | conf=${stage2?['confidence'] ?? '?'} | sev=${stage2?['severity'] ?? '?'} | area=${stage2?['affected_area_pct'] ?? '?'}%',
              ),
            ],
            const SizedBox(height: 8),
            Wrap(spacing: 8, runSpacing: 8, children: [
              Chip(label: Text('mode: ${det['model_mode'] ?? stage2?['model_mode'] ?? 'unknown'}')),
              if (det['status'] == 'non_target' || det['is_target_crop'] == false)
                const Chip(label: Text('non-target')),
              if (isLowConfidence)
                const Chip(label: Text('low-confidence')),
            ]),
            if ((det['warning'] ?? '').toString().isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 8),
                child: Text(det['warning'].toString(), style: const TextStyle(color: Colors.brown, fontWeight: FontWeight.w600)),
              ),
            if (det['needs_review'] == true)
              const Padding(
                padding: EdgeInsets.only(top: 8),
                child: Text('Needs review / low confidence. Verify with KVK/agronomist.', style: TextStyle(color: Colors.brown)),
              ),
            if (det['status'] == 'non_target' || det['is_target_crop'] == false)
              const Padding(
                padding: EdgeInsets.only(top: 8),
                child: Text('Non-target plant/tree: no disease/treatment recommendation shown.', style: TextStyle(color: Colors.deepOrange, fontWeight: FontWeight.w600)),
              ),
            const SizedBox(height: 8),
            FilledButton.tonalIcon(
              onPressed: (_loading || det['diagnosis_id'] == null) ? null : _openResult,
              icon: const Icon(Icons.medical_information),
              label: const Text('Open Result & Treatment'),
            ),
          ],
        ],
        const SizedBox(height: 16),
        Text(t('disclaimer'), style: const TextStyle(color: Colors.brown)),
        const SizedBox(height: 8),
        Text(t('login_optional'), style: const TextStyle(fontSize: 12)),
      ],
    );
  }
}
