import 'dart:math' as math;

import 'package:flutter/material.dart';

/// Interactive focus box emitting a normalized Rect (0..1, left/top/width/height).
/// - Drag inside box => move (clamped)
/// - Drag corner/edge handles => resize (clamped to min size & bounds)
/// - Tap outside box => smoothly recenter at tap (clamped, confirmed tap only)
class FocusFrameOverlay extends StatefulWidget {
  const FocusFrameOverlay({
    super.key,
    this.rect = const Rect.fromLTWH(0.2, 0.2, 0.6, 0.6),
    this.onChanged,
    this.minFraction = 0.18,
    this.label = 'Focus affected part here',
    this.interactive = true,
    this.onActiveChanged,
  });

  final Rect rect;
  final ValueChanged<Rect>? onChanged;
  final double minFraction;
  final String label;
  final bool interactive;

  /// Called with true when a pointer interaction starts, false when it ends/cancels.
  /// Used by parent to lock scroll while the user drags the focus box.
  final ValueChanged<bool>? onActiveChanged;

  @override
  State<FocusFrameOverlay> createState() => _FocusFrameOverlayState();
}

enum _DragMode { none, move, tl, tr, bl, br, l, r, t, b }

class _FocusFrameOverlayState extends State<FocusFrameOverlay>
    with SingleTickerProviderStateMixin {
  // Touch targets sized for real touchscreen use (>=48px). Visual handles are smaller.
  static const double _handleHit = 58; // corner radius (>=56)
  static const double _edgeHit = 34; // distance from edge line each side (>=32)
  static const double _handleVisual = 28;
  static const double _epsilon = 0.0005;
  static const double _tapSlop = 8.0;

  _DragMode _mode = _DragMode.none;
  Rect _dragStartRect = Rect.zero;
  Offset _dragStartPos = Offset.zero;
  Rect? _activeRect; // local rect during drag/animation for smooth rendering
  Rect? _lastNotified;
  int? _activePointer;
  bool _pointerDragActive = false;

  late final AnimationController _anim;
  Animation<Rect?>? _rectAnim;
  VoidCallback? _animListener;

  @override
  void initState() {
    super.initState();
    _anim = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 220),
    );
  }

  @override
  void dispose() {
    _detachAnimListener();
    _anim.dispose();
    super.dispose();
  }

  @override
  void didUpdateWidget(covariant FocusFrameOverlay oldWidget) {
    super.didUpdateWidget(oldWidget);
    // Keep local drag/animation rect stable; only reconcile when idle.
    if (_pointerDragActive || _anim.isAnimating) return;
    final active = _activeRect;
    if (active == null) return;
    if (_sameRect(widget.rect, active) || !_sameRect(widget.rect, oldWidget.rect)) {
      // External rect now matches (commit landed) or changed externally: drop local override.
      _activeRect = null;
    }
  }

  void _detachAnimListener() {
    final l = _animListener;
    if (l != null) {
      _anim.removeListener(l);
      _animListener = null;
    }
  }

  Rect get _currentRect => _activeRect ?? widget.rect;

  Rect _clamp(Rect r) {
    final minW = widget.minFraction.clamp(0.05, 1.0);
    final minH = widget.minFraction.clamp(0.05, 1.0);
    double w = r.width.clamp(minW, 1.0);
    double h = r.height.clamp(minH, 1.0);
    double l = r.left.clamp(0.0, 1.0 - w);
    double t = r.top.clamp(0.0, 1.0 - h);
    // preserve size when clamping position
    if (l + w > 1.0) l = 1.0 - w;
    if (t + h > 1.0) t = 1.0 - h;
    return Rect.fromLTWH(l, t, w, h);
  }

  bool _sameRect(Rect a, Rect b) {
    return (a.left - b.left).abs() < _epsilon &&
        (a.top - b.top).abs() < _epsilon &&
        (a.width - b.width).abs() < _epsilon &&
        (a.height - b.height).abs() < _epsilon;
  }

  void _notify(Rect r, {bool force = false}) {
    final c = _clamp(r);
    if (!force && _lastNotified != null && _sameRect(_lastNotified!, c)) return;
    _lastNotified = c;
    widget.onChanged?.call(c);
  }

  void _setActive(bool active) {
    if (_pointerDragActive == active) return;
    _pointerDragActive = active;
    widget.onActiveChanged?.call(active);
  }

  void _stopAnim() {
    if (_anim.isAnimating) _anim.stop();
    _detachAnimListener();
    _rectAnim = null;
  }

  void _animateTo(Rect target) {
    if (!mounted || widget.onChanged == null) return;
    _stopAnim();
    final begin = _currentRect;
    final end = _clamp(target);
    if (_sameRect(begin, end)) {
      setState(() => _activeRect = null);
      _notify(end, force: true);
      return;
    }
    final anim = RectTween(begin: begin, end: end).animate(
      CurvedAnimation(parent: _anim, curve: Curves.easeOutCubic),
    );
    _rectAnim = anim;
    _animListener = () {
      if (!mounted) return;
      final v = _rectAnim?.value;
      if (v == null) return;
      setState(() => _activeRect = v);
      _notify(v, force: !_anim.isAnimating);
    };
    _anim.addListener(_animListener!);
    _anim
      ..value = 0
      ..forward().whenComplete(() {
        if (!mounted) return;
        if (_rectAnim != anim) return; // superseded by drag/new animation
        _detachAnimListener();
        final v = anim.value ?? end;
        setState(() => _activeRect = null);
        _notify(v, force: true);
      });
  }

  Rect _rectToPx(Rect n, Size s) =>
      Rect.fromLTWH(n.left * s.width, n.top * s.height, n.width * s.width, n.height * s.height);

  _DragMode _hitTest(Offset local, Size size) {
    final r = _rectToPx(_currentRect, size);
    bool near(Offset a, Offset b) => (a - b).distance <= _handleHit;
    // Corners first (highest priority).
    if (near(local, r.topLeft)) return _DragMode.tl;
    if (near(local, r.topRight)) return _DragMode.tr;
    if (near(local, r.bottomLeft)) return _DragMode.bl;
    if (near(local, r.bottomRight)) return _DragMode.br;

    // Edge handles: within edgeHit of edge line and within edge span (inset by corner radius).
    final inset = math.min(_handleHit, math.min(r.width, r.height) / 3);
    final withinX = local.dx >= r.left + inset && local.dx <= r.right - inset;
    final withinY = local.dy >= r.top + inset && local.dy <= r.bottom - inset;
    final nearLeft =
        (local.dx - r.left).abs() <= _edgeHit && local.dy >= r.top - _edgeHit && local.dy <= r.bottom + _edgeHit;
    final nearRight =
        (local.dx - r.right).abs() <= _edgeHit && local.dy >= r.top - _edgeHit && local.dy <= r.bottom + _edgeHit;
    final nearTop =
        (local.dy - r.top).abs() <= _edgeHit && local.dx >= r.left - _edgeHit && local.dx <= r.right + _edgeHit;
    final nearBottom =
        (local.dy - r.bottom).abs() <= _edgeHit && local.dx >= r.left - _edgeHit && local.dx <= r.right + _edgeHit;
    if (nearTop && withinX) return _DragMode.t;
    if (nearBottom && withinX) return _DragMode.b;
    if (nearLeft && withinY) return _DragMode.l;
    if (nearRight && withinY) return _DragMode.r;
    // Also allow edge grab when near edge even if not perfectly within inset (but not corner zone).
    if (nearTop && local.dx >= r.left && local.dx <= r.right) return _DragMode.t;
    if (nearBottom && local.dx >= r.left && local.dx <= r.right) return _DragMode.b;
    if (nearLeft && local.dy >= r.top && local.dy <= r.bottom) return _DragMode.l;
    if (nearRight && local.dy >= r.top && local.dy <= r.bottom) return _DragMode.r;

    if (r.deflate(2).contains(local)) return _DragMode.move;
    return _DragMode.none;
  }

  void _onPointerDown(PointerDownEvent event, Size size) {
    if (!widget.interactive || widget.onChanged == null) return;
    if (_activePointer != null) return; // single-pointer drag only
    _stopAnim();
    _activePointer = event.pointer;
    _setActive(true);
    _mode = _hitTest(event.localPosition, size);
    _dragStartRect = _currentRect;
    _dragStartPos = event.localPosition;
    if (_mode != _DragMode.none) {
      setState(() => _activeRect = _dragStartRect);
    }
  }

  void _onPointerMove(PointerMoveEvent event, Size size) {
    if (event.pointer != _activePointer) return;
    if (!widget.interactive || widget.onChanged == null) return;
    if (_mode == _DragMode.none) return; // tap candidate; no recenter while moving
    final dx = (event.localPosition.dx - _dragStartPos.dx) / size.width;
    final dy = (event.localPosition.dy - _dragStartPos.dy) / size.height;
    final r = _dragStartRect;
    final minF = widget.minFraction.clamp(0.05, 1.0);
    Rect next;
    switch (_mode) {
      case _DragMode.move:
        next = r.shift(Offset(dx, dy));
        break;
      case _DragMode.tl:
        final newLeft = (r.left + dx).clamp(0.0, r.right - minF);
        final newTop = (r.top + dy).clamp(0.0, r.bottom - minF);
        next = Rect.fromLTRB(newLeft, newTop, r.right, r.bottom);
        break;
      case _DragMode.tr:
        final newRight = (r.right + dx).clamp(r.left + minF, 1.0);
        final newTop = (r.top + dy).clamp(0.0, r.bottom - minF);
        next = Rect.fromLTRB(r.left, newTop, newRight, r.bottom);
        break;
      case _DragMode.bl:
        final newLeft = (r.left + dx).clamp(0.0, r.right - minF);
        final newBottom = (r.bottom + dy).clamp(r.top + minF, 1.0);
        next = Rect.fromLTRB(newLeft, r.top, r.right, newBottom);
        break;
      case _DragMode.br:
        final newRight = (r.right + dx).clamp(r.left + minF, 1.0);
        final newBottom = (r.bottom + dy).clamp(r.top + minF, 1.0);
        next = Rect.fromLTRB(r.left, r.top, newRight, newBottom);
        break;
      case _DragMode.l:
        final newLeft = (r.left + dx).clamp(0.0, r.right - minF);
        next = Rect.fromLTRB(newLeft, r.top, r.right, r.bottom);
        break;
      case _DragMode.r:
        final newRight = (r.right + dx).clamp(r.left + minF, 1.0);
        next = Rect.fromLTRB(r.left, r.top, newRight, r.bottom);
        break;
      case _DragMode.t:
        final newTop = (r.top + dy).clamp(0.0, r.bottom - minF);
        next = Rect.fromLTRB(r.left, newTop, r.right, r.bottom);
        break;
      case _DragMode.b:
        final newBottom = (r.bottom + dy).clamp(r.top + minF, 1.0);
        next = Rect.fromLTRB(r.left, r.top, r.right, newBottom);
        break;
      case _DragMode.none:
        return;
    }
    final clamped = _clamp(next);
    setState(() => _activeRect = clamped);
    _notify(clamped);
  }

  void _finishPointer() {
    _activePointer = null;
    _mode = _DragMode.none;
    _setActive(false);
  }

  void _onPointerUp(PointerUpEvent event, Size size) {
    if (event.pointer != _activePointer) return;
    if (!widget.interactive || widget.onChanged == null) {
      _finishPointer();
      return;
    }
    final local = event.localPosition;
    final total = (local - _dragStartPos).distance;
    if (_mode == _DragMode.none) {
      // Tap-to-recenter (single path): only when it was a tap (not a drag) outside the box.
      if (total <= _tapSlop) {
        final r = _rectToPx(_currentRect, size);
        final startedOnControl = _hitTest(_dragStartPos, size) != _DragMode.none;
        if (!startedOnControl && !r.contains(_dragStartPos)) {
          final nx = (_dragStartPos.dx / size.width) - _currentRect.width / 2;
          final ny = (_dragStartPos.dy / size.height) - _currentRect.height / 2;
          _finishPointer();
          _animateTo(Rect.fromLTWH(nx, ny, _currentRect.width, _currentRect.height));
          return;
        }
      }
      _finishPointer();
      return;
    }

    // Commit drag/resize. Keep _activeRect as final rect to avoid one-frame snap to stale widget.rect.
    final finalRect = _clamp(_activeRect ?? _dragStartRect);
    setState(() => _activeRect = finalRect);
    _notify(finalRect, force: true);
    _finishPointer();
  }

  void _onPointerCancel(PointerCancelEvent event, Size size) {
    if (event.pointer != _activePointer) return;
    _stopAnim();
    if (_mode != _DragMode.none) {
      // Revert to drag start to avoid leaving an unintended partial move.
      final restored = _clamp(_dragStartRect);
      setState(() => _activeRect = restored);
      _notify(restored, force: true);
      // Allow didUpdateWidget to clear once parent echoes back.
    }
    _finishPointer();
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(builder: (context, constraints) {
      final size = Size(constraints.maxWidth, constraints.maxHeight);
      final rect = _currentRect;
      final px = _rectToPx(rect, size);
      final interactive = widget.interactive && widget.onChanged != null;
      final active = _mode;
      final borderColor = active != _DragMode.none ? Colors.greenAccent.shade100 : Colors.greenAccent;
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
                    border: Border.all(color: borderColor, width: active != _DragMode.none ? 3.0 : 2.5),
                    borderRadius: BorderRadius.circular(10),
                    color: Colors.greenAccent.withValues(alpha: active == _DragMode.move ? 0.09 : 0.05),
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
          // Corner + edge handles (visual). Pointer events handled by parent Listener.
          ..._buildHandles(px, active),
          // Small center hint icon for "drag".
          if (interactive)
            Positioned(
              left: px.left + px.width / 2 - 14,
              top: px.top + px.height / 2 - 14,
              child: IgnorePointer(
                child: Icon(
                  Icons.open_with,
                  color: active == _DragMode.move ? Colors.white : Colors.white70,
                  size: 28,
                ),
              ),
            ),
        ],
      );

      if (!interactive) {
        return IgnorePointer(child: content);
      }
      return Listener(
        behavior: HitTestBehavior.opaque,
        onPointerDown: (e) => _onPointerDown(e, size),
        onPointerMove: (e) => _onPointerMove(e, size),
        onPointerUp: (e) => _onPointerUp(e, size),
        onPointerCancel: (e) => _onPointerCancel(e, size),
        child: content,
      );
    });
  }

  List<Widget> _buildHandles(Rect px, _DragMode active) {
    Widget corner(_DragMode mode, double left, double top) {
      final isActive = active == mode;
      final s = isActive ? _handleVisual + 4 : _handleVisual;
      return Positioned(
        left: left - s / 2,
        top: top - s / 2,
        child: IgnorePointer(
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 90),
            width: s,
            height: s,
            decoration: BoxDecoration(
              color: isActive ? Colors.white : Colors.greenAccent,
              borderRadius: BorderRadius.circular(6),
              border: Border.all(color: isActive ? Colors.greenAccent : Colors.white, width: 2),
              boxShadow: const [BoxShadow(color: Colors.black45, blurRadius: 3)],
            ),
          ),
        ),
      );
    }

    Widget edgeBar(_DragMode mode, {required double left, required double top, required double width, required double height}) {
      final isActive = active == mode;
      return Positioned(
        left: left,
        top: top,
        width: width,
        height: height,
        child: IgnorePointer(
          child: Center(
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 90),
              width: width >= height ? math.min(36.0, width * 0.4) : 6,
              height: height > width ? math.min(36.0, height * 0.4) : 6,
              decoration: BoxDecoration(
                color: isActive ? Colors.white : Colors.greenAccent.withValues(alpha: 0.95),
                borderRadius: BorderRadius.circular(4),
                border: Border.all(color: isActive ? Colors.greenAccent : Colors.white70, width: 1),
                boxShadow: const [BoxShadow(color: Colors.black38, blurRadius: 2)],
              ),
            ),
          ),
        ),
      );
    }

    final cx = px.left + px.width / 2;
    final cy = px.top + px.height / 2;
    const edgeLen = 52.0; // visual touch affordance zone (matches larger hit target)
    return [
      // Edge handles (midpoints)
      edgeBar(_DragMode.t, left: cx - edgeLen / 2, top: px.top - edgeLen / 2, width: edgeLen, height: edgeLen),
      edgeBar(_DragMode.b, left: cx - edgeLen / 2, top: px.bottom - edgeLen / 2, width: edgeLen, height: edgeLen),
      edgeBar(_DragMode.l, left: px.left - edgeLen / 2, top: cy - edgeLen / 2, width: edgeLen, height: edgeLen),
      edgeBar(_DragMode.r, left: px.right - edgeLen / 2, top: cy - edgeLen / 2, width: edgeLen, height: edgeLen),
      // Corners on top
      corner(_DragMode.tl, px.left, px.top),
      corner(_DragMode.tr, px.right, px.top),
      corner(_DragMode.bl, px.left, px.bottom),
      corner(_DragMode.br, px.right, px.bottom),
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
