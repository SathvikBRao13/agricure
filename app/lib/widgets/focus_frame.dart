import 'package:flutter/material.dart';

/// Interactive focus box emitting a normalized Rect (0..1, left/top/width/height).
/// - Drag inside box => move (clamped)
/// - Drag corner handles => resize (clamped to min size & bounds)
/// - Tap outside box => smoothly recenter at tap (clamped)
class FocusFrameOverlay extends StatefulWidget {
  const FocusFrameOverlay({
    super.key,
    this.rect = const Rect.fromLTWH(0.2, 0.2, 0.6, 0.6),
    this.onChanged,
    this.minFraction = 0.18,
    this.label = 'Focus affected part here',
    this.interactive = true,
  });

  final Rect rect;
  final ValueChanged<Rect>? onChanged;
  final double minFraction;
  final String label;
  final bool interactive;

  @override
  State<FocusFrameOverlay> createState() => _FocusFrameOverlayState();
}

enum _DragMode { none, move, tl, tr, bl, br }

class _FocusFrameOverlayState extends State<FocusFrameOverlay>
    with SingleTickerProviderStateMixin {
  static const double _handleHit = 44;
  static const double _handleVisual = 24;
  _DragMode _mode = _DragMode.none;
  Rect _dragStartRect = Rect.zero;
  Offset _dragStartPos = Offset.zero;
  AnimationController? _anim;
  Animation<Rect?>? _rectAnim;

  @override
  void dispose() {
    _anim?.dispose();
    super.dispose();
  }

  Rect _clamp(Rect r) {
    double w = r.width.clamp(widget.minFraction, 1.0);
    double h = r.height.clamp(widget.minFraction, 1.0);
    double l = r.left.clamp(0.0, 1.0 - w);
    double t = r.top.clamp(0.0, 1.0 - h);
    return Rect.fromLTWH(l, t, w, h);
  }

  void _notify(Rect r) {
    widget.onChanged?.call(_clamp(r));
  }

  void _animateTo(Rect target) {
    if (widget.onChanged == null) return;
    _anim?.dispose();
    final controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 220),
    );
    final anim = RectTween(begin: widget.rect, end: _clamp(target)).animate(
      CurvedAnimation(parent: controller, curve: Curves.easeOutCubic),
    );
    _anim = controller;
    _rectAnim = anim;
    controller.addListener(() {
      final v = _rectAnim?.value;
      if (v != null) _notify(v);
    });
    controller.forward();
  }

  _DragMode _hitTest(Offset local, Size size) {
    final r = _rectToPx(widget.rect, size);
    bool near(Offset a, Offset b) => (a - b).distance <= _handleHit;
    if (near(local, r.topLeft)) return _DragMode.tl;
    if (near(local, r.topRight)) return _DragMode.tr;
    if (near(local, r.bottomLeft)) return _DragMode.bl;
    if (near(local, r.bottomRight)) return _DragMode.br;
    if (r.contains(local)) return _DragMode.move;
    return _DragMode.none;
  }

  Rect _rectToPx(Rect n, Size s) =>
      Rect.fromLTWH(n.left * s.width, n.top * s.height, n.width * s.width, n.height * s.height);

  void _onPanStart(DragStartDetails d, Size size) {
    if (!widget.interactive || widget.onChanged == null) return;
    _anim?.stop();
    _mode = _hitTest(d.localPosition, size);
    _dragStartRect = widget.rect;
    _dragStartPos = d.localPosition;
  }

  void _onPanUpdate(DragUpdateDetails d, Size size) {
    if (!widget.interactive || widget.onChanged == null) return;
    if (_mode == _DragMode.none) return;
    final dx = (d.localPosition.dx - _dragStartPos.dx) / size.width;
    final dy = (d.localPosition.dy - _dragStartPos.dy) / size.height;
    Rect r = _dragStartRect;
    switch (_mode) {
      case _DragMode.move:
        r = r.shift(Offset(dx, dy));
        break;
      case _DragMode.tl:
        final newLeft = (r.left + dx).clamp(0.0, r.right - widget.minFraction);
        final newTop = (r.top + dy).clamp(0.0, r.bottom - widget.minFraction);
        r = Rect.fromLTRB(newLeft, newTop, r.right, r.bottom);
        break;
      case _DragMode.tr:
        final newRight = (r.right + dx).clamp(r.left + widget.minFraction, 1.0);
        final newTop = (r.top + dy).clamp(0.0, r.bottom - widget.minFraction);
        r = Rect.fromLTRB(r.left, newTop, newRight, r.bottom);
        break;
      case _DragMode.bl:
        final newLeft = (r.left + dx).clamp(0.0, r.right - widget.minFraction);
        final newBottom = (r.bottom + dy).clamp(r.top + widget.minFraction, 1.0);
        r = Rect.fromLTRB(newLeft, r.top, r.right, newBottom);
        break;
      case _DragMode.br:
        final newRight = (r.right + dx).clamp(r.left + widget.minFraction, 1.0);
        final newBottom = (r.bottom + dy).clamp(r.top + widget.minFraction, 1.0);
        r = Rect.fromLTRB(r.left, r.top, newRight, newBottom);
        break;
      case _DragMode.none:
        break;
    }
    _notify(r);
  }

  void _onPanEnd(DragEndDetails _) {
    _mode = _DragMode.none;
  }

  void _onTapDown(TapDownDetails d, Size size) {
    if (!widget.interactive || widget.onChanged == null) return;
    final r = _rectToPx(widget.rect, size);
    if (r.contains(d.localPosition)) return; // don't recenter when tapping inside
    final nx = (d.localPosition.dx / size.width) - widget.rect.width / 2;
    final ny = (d.localPosition.dy / size.height) - widget.rect.height / 2;
    _animateTo(Rect.fromLTWH(nx, ny, widget.rect.width, widget.rect.height));
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, constraints) {
      final size = Size(constraints.maxWidth, constraints.maxHeight);
      final px = _rectToPx(widget.rect, size);
      final interactive = widget.interactive && widget.onChanged != null;
      final content = Stack(
        fit: StackFit.expand,
        children: [
          // Dimmed scrim outside focus box.
          CustomPaint(
            size: size,
            painter: _ScrimPainter(rect: px),
          ),
          // Focus box border + 3x3 rule-of-thirds grid + label.
          Positioned(
            left: px.left,
            top: px.top,
            width: px.width,
            height: px.height,
            child: IgnorePointer(
              child: CustomPaint(
                painter: _FocusGridPainter(),
                child: Container(
                  decoration: BoxDecoration(
                    border: Border.all(color: Colors.greenAccent, width: 2.5),
                    borderRadius: BorderRadius.circular(10),
                    color: Colors.greenAccent.withValues(alpha: 0.05),
                  ),
                  child: Align(
                    alignment: Alignment.topCenter,
                    child: Padding(
                      padding: const EdgeInsets.all(6),
                      child: Text(
                        widget.label,
                        textAlign: TextAlign.center,
                        style: const TextStyle(
                          color: Colors.white,
                          fontWeight: FontWeight.bold,
                          fontSize: 12,
                          shadows: [Shadow(blurRadius: 4, color: Colors.black)],
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
          // Corner handles (visual). Gestures handled by parent GestureDetector.
          ..._buildHandles(px),
          // Small center hint icon for "drag".
          if (interactive)
            Positioned(
              left: px.left + px.width / 2 - 14,
              top: px.top + px.height / 2 - 14,
              child: const IgnorePointer(
                child: Icon(Icons.open_with, color: Colors.white70, size: 28),
              ),
            ),
        ],
      );

      if (!interactive) {
        return IgnorePointer(child: content);
      }
      return GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTapDown: (d) => _onTapDown(d, size),
        onPanStart: (d) => _onPanStart(d, size),
        onPanUpdate: (d) => _onPanUpdate(d, size),
        onPanEnd: _onPanEnd,
        child: content,
      );
    });
  }

  List<Widget> _buildHandles(Rect px) {
    Widget handle(Alignment align, double left, double top) {
      return Positioned(
        left: left - _handleVisual / 2,
        top: top - _handleVisual / 2,
        child: IgnorePointer(
          child: Container(
            width: _handleVisual,
            height: _handleVisual,
            decoration: BoxDecoration(
              color: Colors.greenAccent,
              borderRadius: BorderRadius.circular(5),
              border: Border.all(color: Colors.white, width: 2),
              boxShadow: const [BoxShadow(color: Colors.black45, blurRadius: 3)],
            ),
          ),
        ),
      );
    }

    return [
      handle(Alignment.topLeft, px.left, px.top),
      handle(Alignment.topRight, px.right, px.top),
      handle(Alignment.bottomLeft, px.left, px.bottom),
      handle(Alignment.bottomRight, px.right, px.bottom),
    ];
  }
}

class _FocusGridPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final p = Paint()
      ..color = Colors.greenAccent.withValues(alpha: 0.38)
      ..strokeWidth = 1.0;
    for (int i = 1; i <= 2; i++) {
      final dx = size.width * i / 3.0;
      final dy = size.height * i / 3.0;
      canvas.drawLine(Offset(dx, 0), Offset(dx, size.height), p);
      canvas.drawLine(Offset(0, dy), Offset(size.width, dy), p);
    }
  }

  @override
  bool shouldRepaint(covariant _FocusGridPainter oldDelegate) => false;
}

class _ScrimPainter extends CustomPainter {
  _ScrimPainter({required this.rect});
  final Rect rect;

  @override
  void paint(Canvas canvas, Size size) {
    final outer = Path()..addRect(Offset.zero & size);
    final inner = Path()
      ..addRRect(RRect.fromRectAndRadius(rect, const Radius.circular(10)));
    final diff = Path.combine(PathOperation.difference, outer, inner);
    canvas.drawPath(diff, Paint()..color = const Color(0x88000000));
    // subtle border glow around selected area
    canvas.drawRRect(
      RRect.fromRectAndRadius(rect, const Radius.circular(10)),
      Paint()
        ..color = Colors.greenAccent.withValues(alpha: 0.25)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1,
    );
  }

  @override
  bool shouldRepaint(covariant _ScrimPainter oldDelegate) => oldDelegate.rect != rect;
}

class GhostOverlay extends StatelessWidget {
  const GhostOverlay({super.key, this.opacity = 0.35});
  final double opacity;
  @override
  Widget build(BuildContext context) {
    return IgnorePointer(
      child: Opacity(
        opacity: opacity,
        child: Container(
          decoration: BoxDecoration(border: Border.all(color: Colors.amber, width: 2)),
          child: const Center(child: Text('Baseline ghost overlay', style: TextStyle(color: Colors.amber, fontWeight: FontWeight.bold))),
        ),
      ),
    );
  }
}