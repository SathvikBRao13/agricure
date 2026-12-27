import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../l10n/strings.dart';
import '../widgets/focus_frame.dart';

class TimelineScreen extends StatefulWidget {
  const TimelineScreen({super.key, required this.lang});
  final String lang;
  @override
  State<TimelineScreen> createState() => _TimelineScreenState();
}

class _TimelineScreenState extends State<TimelineScreen> {
  final ImagePicker _picker = ImagePicker();
  XFile? _baseline;
  XFile? _followup;
  String status = 'Capture baseline then follow-up (same angle) to compare.';

  Future<void> _pick(bool baseline, ImageSource source) async {
    try {
      final x = await _picker.pickImage(source: source, imageQuality: 85, maxWidth: 1600);
      if (x == null || !mounted) return;
      setState(() {
        if (baseline) { _baseline = x; } else { _followup = x; }
        status = 'Ready. Use backend /followup/compare for real delta (tree_id + baseline_diagnosis_id).';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => status = 'Could not pick image: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    String t(String k) => L10n.s(widget.lang, k);
    return ListView(padding: const EdgeInsets.all(16), children: [
      Text(t('timeline'), style: Theme.of(context).textTheme.headlineSmall),
      const SizedBox(height:8),
      const ListTile(leading: Icon(Icons.eco), title: Text('Tree/Plot label + GPS (optional)'), subtitle: Text('Create tree, save baseline scan, rescan with ghost overlay.')),
      const SizedBox(height:8),
      Text('Baseline', style: const TextStyle(fontWeight: FontWeight.bold)),
      AspectRatio(aspectRatio: 1.2, child: Stack(children:[Container(color: Colors.black12, child: _baseline==null? const Center(child: Icon(Icons.photo, size: 64)) : Image.file(File(_baseline!.path), fit: BoxFit.cover, width: double.infinity)), const FocusFrameOverlay()])),
      Row(children:[TextButton.icon(onPressed: ()=>_pick(true, ImageSource.camera), icon: const Icon(Icons.camera_alt), label: const Text('Camera')), TextButton.icon(onPressed: ()=>_pick(true, ImageSource.gallery), icon: const Icon(Icons.photo), label: const Text('Gallery'))]),
      const SizedBox(height:8),
      Text('Follow-up (ghost overlay guide)', style: const TextStyle(fontWeight: FontWeight.bold)),
      AspectRatio(aspectRatio: 1.2, child: Stack(children:[Container(color: Colors.black12, child: _followup==null? const Center(child: Icon(Icons.photo_camera_back, size: 64)) : Image.file(File(_followup!.path), fit: BoxFit.cover, width: double.infinity)), const GhostOverlay()])),
      Row(children:[TextButton.icon(onPressed: ()=>_pick(false, ImageSource.camera), icon: const Icon(Icons.camera_alt), label: const Text('Camera')), TextButton.icon(onPressed: ()=>_pick(false, ImageSource.gallery), icon: const Icon(Icons.photo), label: const Text('Gallery'))]),
      const SizedBox(height:8),
      Text(status),
      const SizedBox(height:8),
      const ListTile(leading: Icon(Icons.compare), title: Text('Compare / Cure Status'), subtitle: Text('Outcome: Cured / Improving / No Change / Worsening. If not improving -> next verified step + Case Card share.')),
    ]);
  }
}
