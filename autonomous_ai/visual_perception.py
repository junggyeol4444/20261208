import argparse
from dataclasses import dataclass, field
import importlib.util
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import time

from .web_search import USER_AGENT


def _has_module(name):
  return importlib.util.find_spec(name) is not None


def describe_capabilities():
  """현재 환경에서 사용 가능한 시각/화면 인식 백엔드를 솔직하게 점검해 반환한다."""
  has_pil = _has_module("PIL")
  has_mss = _has_module("mss")
  has_pw = _has_module("playwright")
  has_tess = _has_module("pytesseract")
  has_easyocr = _has_module("easyocr")
  os_name = platform.system().lower()
  cli_capture = None
  if os_name == "darwin" and shutil.which("screencapture"):
    cli_capture = "screencapture"
  elif os_name == "linux" and shutil.which("scrot"):
    cli_capture = "scrot"
  elif os_name == "windows" and shutil.which("powershell"):
    cli_capture = "powershell"

  return {
      "stdlib_image_core": True,
      "stdlib_formats": [".bmp", ".ppm", ".png(metadata-only)"],
      "pillow": {
          "installed": has_pil,
          "purpose": "PNG/JPEG/WebP 픽셀 디코딩 및 이미지 처리",
          "install": "pip install pillow",
      },
      "mss": {
          "installed": has_mss,
          "purpose": "고속 실시간 모니터 화면 캡처",
          "install": "pip install mss",
      },
      "playwright": {
          "installed": has_pw,
          "purpose": "웹페이지 실제 브라우저 렌더링 스크린샷 + 시각 DOM 박스",
          "install": "pip install playwright && playwright install chromium",
      },
      "pytesseract": {
          "installed": has_tess,
          "purpose": "스크린샷/이미지에서 화면 텍스트 OCR 읽기",
          "install": "pip install pytesseract (및 시스템 Tesseract 설치)",
      },
      "easyocr": {
          "installed": has_easyocr,
          "purpose": "한국어·영어 딥러닝 OCR 대안 백엔드",
          "install": "pip install easyocr",
      },
      "os_screen_cli": cli_capture,
      "live_screen_capture_ready": bool(has_mss or has_pil or cli_capture),
      "visual_browser_ready": bool(has_pw),
      "ocr_ready": bool(has_tess or has_easyocr),
  }


def save_bmp(path, width, height, rgb_rows):
  """순수 Python으로 비압축 24-bit BMP 파일을 저장한다."""
  row_bytes = width * 3
  pad = (4 - (row_bytes % 4)) % 4
  stride = row_bytes + pad
  pixel_size = stride * height
  file_size = 54 + pixel_size

  header = struct.pack(
      "<2sIHHI",
      b"BM",
      file_size,
      0,
      0,
      54,
  )
  dib = struct.pack(
      "<IIIHHIIIIII",
      40,
      width,
      height,
      1,
      24,
      0,
      pixel_size,
      2835,
      2835,
      0,
      0,
  )
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, "wb") as f:
    f.write(header)
    f.write(dib)
    pad_bytes = b"\x00" * pad
    # BMP 기본 bottom-up 저장
    for y in range(height - 1, -1, -1):
      row = rgb_rows[y]
      buf = bytearray(row_bytes)
      for x in range(width):
        r, g, b = row[x]
        i = x * 3
        buf[i] = max(0, min(255, int(b)))
        buf[i + 1] = max(0, min(255, int(g)))
        buf[i + 2] = max(0, min(255, int(r)))
      f.write(buf)
      if pad:
        f.write(pad_bytes)


def _rgb_to_lum(r, g, b):
  return 0.299 * r + 0.587 * g + 0.114 * b


def _rgb_to_sat(r, g, b):
  mx = max(r, g, b)
  mn = min(r, g, b)
  if mx <= 0:
    return 0.0
  return (mx - mn) / float(mx)


def _quantize_color(r, g, b, step=32):
  return (
      min(255, (int(r) // step) * step + step // 2),
      min(255, (int(g) // step) * step + step // 2),
      min(255, (int(b) // step) * step + step // 2),
  )


def _hex_color(rgb):
  return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


@dataclass
class VisualFrame:
  width: int
  height: int
  source: str = ""
  raw_format: str = "unknown"
  # 다운샘플된 RGB 격자: grid_rows[y][x] = (r, g, b)
  grid: list = field(default_factory=list)
  avg_brightness: float = 0.0
  contrast: float = 0.0
  h_edge_density: float = 0.0
  v_edge_density: float = 0.0
  dominant_colors: list = field(default_factory=list)
  metadata_only: bool = False
  extra: dict = field(default_factory=dict)

  @property
  def grid_h(self):
    return len(self.grid)

  @property
  def grid_w(self):
    return len(self.grid[0]) if self.grid else 0

  def luminance_signature(self, cols=16, rows=12):
    """화면 변화 감지를 위한 저해상도 휘도(0~255) 서명 벡터를 반환한다."""
    if not self.grid:
      return []
    gh = self.grid_h
    gw = self.grid_w
    sig = []
    for ry in range(rows):
      y0 = int(ry * gh / rows)
      y1 = max(y0 + 1, int((ry + 1) * gh / rows))
      for rx in range(cols):
        x0 = int(rx * gw / cols)
        x1 = max(x0 + 1, int((rx + 1) * gw / cols))
        tot = 0.0
        cnt = 0
        for yy in range(y0, min(gh, y1)):
          row = self.grid[yy]
          for xx in range(x0, min(gw, x1)):
            r, g, b = row[xx]
            tot += _rgb_to_lum(r, g, b)
            cnt += 1
        sig.append(round(tot / max(1, cnt), 2))
    return sig

  def to_summary_dict(self):
    return {
        "source": self.source,
        "format": self.raw_format,
        "width": self.width,
        "height": self.height,
        "metadata_only": self.metadata_only,
        "avg_brightness": round(self.avg_brightness, 2),
        "contrast": round(self.contrast, 2),
        "h_edge_density": round(self.h_edge_density, 4),
        "v_edge_density": round(self.v_edge_density, 4),
        "dominant_colors": list(self.dominant_colors),
    }


def _compute_frame_stats(frame):
  if not frame.grid:
    return frame
  gh = frame.grid_h
  gw = frame.grid_w
  lums = []
  color_counts = {}
  h_edges = 0
  v_edges = 0
  h_cnt = 0
  v_cnt = 0

  lum_grid = [[0.0] * gw for _ in range(gh)]
  for y in range(gh):
    row = frame.grid[y]
    for x in range(gw):
      r, g, b = row[x]
      lum = _rgb_to_lum(r, g, b)
      lum_grid[y][x] = lum
      lums.append(lum)
      qc = _quantize_color(r, g, b)
      color_counts[qc] = color_counts.get(qc, 0) + 1

  for y in range(gh):
    for x in range(gw):
      cur = lum_grid[y][x]
      if x + 1 < gw:
        if abs(cur - lum_grid[y][x + 1]) >= 22.0:
          h_edges += 1
        h_cnt += 1
      if y + 1 < gh:
        if abs(cur - lum_grid[y + 1][x]) >= 22.0:
          v_edges += 1
        v_cnt += 1

  mean_l = sum(lums) / max(1, len(lums))
  var_l = sum((l - mean_l) ** 2 for l in lums) / max(1, len(lums))
  frame.avg_brightness = mean_l
  frame.contrast = math.sqrt(var_l)
  frame.h_edge_density = h_edges / max(1, h_cnt)
  frame.v_edge_density = v_edges / max(1, v_cnt)

  top_cols = sorted(color_counts.items(), key=lambda kv: kv[1], reverse=True)[:4]
  total_px = max(1, gh * gw)
  frame.dominant_colors = [
      {"hex": _hex_color(c), "rgb": list(c), "ratio": round(cnt / total_px, 3)}
      for c, cnt in top_cols
  ]
  return frame


def _downsample_grid(rgb_rows, width, height, max_w=120, max_h=90):
  if width <= 0 or height <= 0 or not rgb_rows:
    return []
  step_x = max(1.0, width / float(max_w))
  step_y = max(1.0, height / float(max_h))
  out_w = max(1, min(width, int(round(width / step_x))))
  out_h = max(1, min(height, int(round(height / step_y))))
  grid = []
  for oy in range(out_h):
    sy = min(height - 1, int(oy * height / out_h))
    src_row = rgb_rows[sy]
    dst_row = []
    for ox in range(out_w):
      sx = min(width - 1, int(ox * width / out_w))
      dst_row.append(src_row[sx])
    grid.append(dst_row)
  return grid


def load_bmp(path, max_w=120, max_h=90):
  """순수 stdlib로 비압축 24/32-bit BMP 이미지를 읽어 VisualFrame으로 변환한다."""
  with open(path, "rb") as f:
    data = f.read()
  if len(data) < 54 or data[:2] != b"BM":
    raise ValueError(f"유효하지 않은 BMP 파일: {path}")
  pixel_offset = struct.unpack_from("<I", data, 10)[0]
  dib_size = struct.unpack_from("<I", data, 14)[0]
  if dib_size < 40:
    raise ValueError(f"지원하지 않는 BMP DIB 헤더 크기: {dib_size}")
  width, raw_height = struct.unpack_from("<ii", data, 18)
  bpp = struct.unpack_from("<H", data, 28)[0]
  compression = struct.unpack_from("<I", data, 30)[0]
  if compression != 0 or bpp not in (24, 32):
    raise ValueError(
        f"비압축 24/32-bit BMP만 stdlib에서 지원합니다 (bpp={bpp}, compression={compression})."
    )
  top_down = raw_height < 0
  height = abs(raw_height)
  bytes_per_px = bpp // 8
  stride = ((width * bytes_per_px + 3) // 4) * 4

  rgb_rows = [[(0, 0, 0)] * width for _ in range(height)]
  for row_idx in range(height):
    dst_y = row_idx if top_down else (height - 1 - row_idx)
    base = pixel_offset + row_idx * stride
    row = rgb_rows[dst_y]
    for x in range(width):
      off = base + x * bytes_per_px
      if off + 3 > len(data):
        break
      b, g, r = data[off], data[off + 1], data[off + 2]
      row[x] = (r, g, b)

  grid = _downsample_grid(rgb_rows, width, height, max_w=max_w, max_h=max_h)
  frame = VisualFrame(width=width, height=height, source=path, raw_format="bmp", grid=grid)
  return _compute_frame_stats(frame)


def load_ppm(path, max_w=120, max_h=90):
  """순수 stdlib로 PPM(P6 바이너리 / P3 ASCII) 이미지를 읽어 VisualFrame으로 변환한다."""
  with open(path, "rb") as f:
    raw = f.read()
  pos = 0
  tokens = []

  def _next_token():
    nonlocal pos
    n = len(raw)
    while pos < n:
      c = raw[pos : pos + 1]
      if c in b" \t\r\n":
        pos += 1
      elif c == b"#":
        while pos < n and raw[pos : pos + 1] != b"\n":
          pos += 1
      else:
        break
    start = pos
    while pos < n and raw[pos : pos + 1] not in b" \t\r\n#":
      pos += 1
    return raw[start:pos].decode("ascii", errors="ignore")

  for _ in range(4):
    tokens.append(_next_token())
  magic, w_s, h_s, maxval_s = tokens
  if magic not in ("P6", "P3"):
    raise ValueError(f"지원하지 않는 PPM 매직 헤더: {magic}")
  width, height, maxval = int(w_s), int(h_s), max(1, int(maxval_s))
  scale = 255.0 / float(maxval)

  rgb_rows = [[(0, 0, 0)] * width for _ in range(height)]
  if magic == "P6":
    # 단일 공백/개행 문자 건너뛰기
    if pos < len(raw) and raw[pos : pos + 1] in b" \t\r\n":
      pos += 1
    idx = pos
    for y in range(height):
      row = rgb_rows[y]
      for x in range(width):
        if idx + 3 > len(raw):
          break
        r = int(raw[idx] * scale)
        g = int(raw[idx + 1] * scale)
        b = int(raw[idx + 2] * scale)
        row[x] = (r, g, b)
        idx += 3
  else:
    for y in range(height):
      row = rgb_rows[y]
      for x in range(width):
        r = int(int(_next_token() or "0") * scale)
        g = int(int(_next_token() or "0") * scale)
        b = int(int(_next_token() or "0") * scale)
        row[x] = (r, g, b)

  grid = _downsample_grid(rgb_rows, width, height, max_w=max_w, max_h=max_h)
  frame = VisualFrame(width=width, height=height, source=path, raw_format="ppm", grid=grid)
  return _compute_frame_stats(frame)


def read_png_metadata(path):
  """순수 stdlib로 PNG 파일 시그니처와 IHDR 메타데이터를 읽는다."""
  with open(path, "rb") as f:
    sig = f.read(8)
    if sig != b"\x89PNG\r\n\x1a\n":
      raise ValueError(f"유효하지 않은 PNG 파일: {path}")
    chunk_len = struct.unpack(">I", f.read(4))[0]
    chunk_type = f.read(4)
    if chunk_type != b"IHDR" or chunk_len < 13:
      raise ValueError("PNG IHDR 청크를 읽을 수 없습니다.")
    width, height, bit_depth, color_type = struct.unpack(">IIBB", f.read(10))
  return {
      "width": width,
      "height": height,
      "bit_depth": bit_depth,
      "color_type": color_type,
  }


def load_visual_frame(path, max_w=120, max_h=90):
  """확장자에 따라 stdlib 디코더 또는 선택형 Pillow 백엔드로 VisualFrame을 로드한다."""
  ext = os.path.splitext(path)[1].lower()
  if ext == ".bmp":
    return load_bmp(path, max_w=max_w, max_h=max_h)
  if ext == ".ppm":
    return load_ppm(path, max_w=max_w, max_h=max_h)

  if _has_module("PIL"):
    try:
      from PIL import Image

      with Image.open(path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        rgb.thumbnail((max_w, max_h))
        sw, sh = rgb.size
        px = list(rgb.getdata())
        grid = [px[y * sw : (y + 1) * sw] for y in range(sh)]
      frame = VisualFrame(
          width=orig_w,
          height=orig_h,
          source=path,
          raw_format=ext.lstrip(".") or "image",
          grid=grid,
      )
      return _compute_frame_stats(frame)
    except Exception:
      if ext != ".png":
        raise

  if ext == ".png":
    meta = read_png_metadata(path)
    return VisualFrame(
        width=meta["width"],
        height=meta["height"],
        source=path,
        raw_format="png",
        grid=[],
        metadata_only=True,
        extra=meta,
    )

  raise ValueError(
      f"'{ext}' 형식은 Pillow 설치가 필요합니다 (pip install pillow). "
      "순수 stdlib 모드에서는 .bmp / .ppm / .png(메타데이터)를 지원합니다."
  )


class VisualLayoutAnalyzer:
  """화면(모니터/렌더된 페이지)을 공간 격자로 분할해 헤더·본문·사이드바·버튼·이미지 영역을 인식한다."""

  def __init__(self, cols=12, rows=8):
    self.cols = int(cols)
    self.rows = int(rows)

  def _cell_stats(self, grid, x0, y0, x1, y1):
    lums = []
    sats = []
    rs = gs = bs = 0.0
    edges = 0
    ecnt = 0
    for y in range(y0, y1):
      row = grid[y]
      for x in range(x0, x1):
        r, g, b = row[x]
        rs += r
        gs += g
        bs += b
        lum = _rgb_to_lum(r, g, b)
        lums.append(lum)
        sats.append(_rgb_to_sat(r, g, b))
        if x + 1 < x1:
          r2, g2, b2 = row[x + 1]
          if abs(lum - _rgb_to_lum(r2, g2, b2)) >= 20.0:
            edges += 1
          ecnt += 1
        if y + 1 < y1:
          r2, g2, b2 = grid[y + 1][x]
          if abs(lum - _rgb_to_lum(r2, g2, b2)) >= 20.0:
            edges += 1
          ecnt += 1
    n = max(1, len(lums))
    mean_l = sum(lums) / n
    var_l = sum((l - mean_l) ** 2 for l in lums) / n
    return {
        "mean_rgb": (rs / n, gs / n, bs / n),
        "mean_lum": mean_l,
        "std_lum": math.sqrt(var_l),
        "mean_sat": sum(sats) / n,
        "edge_density": edges / max(1, ecnt),
    }

  def analyze(self, frame):
    if frame.metadata_only or not frame.grid:
      return {
          "layout_type": "metadata_only",
          "regions": [],
          "grid_cols": self.cols,
          "grid_rows": self.rows,
          "summary": f"픽셀 데이터 없음 ({frame.width}x{frame.height}, {frame.raw_format})",
      }

    gh = frame.grid_h
    gw = frame.grid_w
    bg_lum = (
        _rgb_to_lum(*frame.dominant_colors[0]["rgb"])
        if frame.dominant_colors
        else frame.avg_brightness
    )

    cells = [[None] * self.cols for _ in range(self.rows)]
    for ry in range(self.rows):
      y0 = int(ry * gh / self.rows)
      y1 = max(y0 + 1, int((ry + 1) * gh / self.rows))
      for rx in range(self.cols):
        x0 = int(rx * gw / self.cols)
        x1 = max(x0 + 1, int((rx + 1) * gw / self.cols))
        cells[ry][rx] = self._cell_stats(frame.grid, x0, y0, x1, y1)

    regions = []

    # 1. 상단 헤더/내비게이션 밴드 감지
    top_row = cells[0]
    top_diff_cnt = sum(
        1 for c in top_row if abs(c["mean_lum"] - bg_lum) >= 20.0 or c["mean_sat"] >= 0.25
    )
    if top_diff_cnt >= max(4, int(self.cols * 0.55)):
      regions.append({
          "type": "header_nav",
          "bbox_norm": [0.0, 0.0, 1.0, round(1.0 / self.rows, 3)],
          "confidence": round(min(0.98, 0.55 + (top_diff_cnt / self.cols) * 0.4), 3),
      })

    # 2. 하단 푸터 밴드 감지
    bot_row = cells[-1]
    bot_diff_cnt = sum(1 for c in bot_row if abs(c["mean_lum"] - bg_lum) >= 20.0)
    if bot_diff_cnt >= max(4, int(self.cols * 0.6)):
      regions.append({
          "type": "footer",
          "bbox_norm": [0.0, round((self.rows - 1) / self.rows, 3), 1.0, 1.0],
          "confidence": round(min(0.95, 0.50 + (bot_diff_cnt / self.cols) * 0.35), 3),
      })

    # 3. 좌/우 사이드바 감지 (중간 행들에서 일관된 밝기/색상 차이)
    mid_y_start = 1
    mid_y_end = max(2, self.rows - 1)
    mid_h = max(1, mid_y_end - mid_y_start)
    for side_name, col_indices in (("sidebar_left", (0, 1)), ("sidebar_right", (self.cols - 2, self.cols - 1))):
      distinct = 0
      total = 0
      for ry in range(mid_y_start, mid_y_end):
        for rx in col_indices:
          c = cells[ry][rx]
          total += 1
          if abs(c["mean_lum"] - bg_lum) >= 16.0:
            distinct += 1
      if total > 0 and (distinct / total) >= 0.7:
        x0 = col_indices[0] / self.cols
        x1 = (col_indices[-1] + 1) / self.cols
        regions.append({
            "type": side_name,
            "bbox_norm": [round(x0, 3), round(mid_y_start / self.rows, 3), round(x1, 3), round(mid_y_end / self.rows, 3)],
            "confidence": round(min(0.94, 0.5 + (distinct / total) * 0.4), 3),
        })

    # 4. 버튼/CTA(작고 대비·채도 높은 사각형) 및 미디어/이미지 박스 감지
    cta_cells = []
    media_cells = []
    text_cells = []
    for ry in range(mid_y_start, mid_y_end):
      for rx in range(self.cols):
        c = cells[ry][rx]
        lum_diff = abs(c["mean_lum"] - bg_lum)
        if c["mean_sat"] >= 0.42 and lum_diff >= 30.0:
          cta_cells.append((rx, ry, c))
        elif c["std_lum"] >= 26.0 and c["edge_density"] >= 0.14 and lum_diff >= 18.0:
          media_cells.append((rx, ry, c))
        elif c["edge_density"] >= 0.08:
          text_cells.append((rx, ry, c))

    # CTA와 미디어 클러스터링 (단순 연결 영역)
    def _cluster_cells(items, label, max_area=None, min_cells=1):
      pts = {(x, y) for x, y, _ in items}
      visited = set()
      found = []
      for p in pts:
        if p in visited:
          continue
        stack = [p]
        comp = []
        visited.add(p)
        while stack:
          cx, cy = stack.pop()
          comp.append((cx, cy))
          for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            np = (cx + dx, cy + dy)
            if np in pts and np not in visited:
              visited.add(np)
              stack.append(np)
        if len(comp) < min_cells:
          continue
        if max_area is not None and len(comp) > max_area:
          continue
        xs = [p[0] for p in comp]
        ys = [p[1] for p in comp]
        found.append({
            "type": label,
            "bbox_norm": [
                round(min(xs) / self.cols, 3),
                round(min(ys) / self.rows, 3),
                round((max(xs) + 1) / self.cols, 3),
                round((max(ys) + 1) / self.rows, 3),
            ],
            "cells": len(comp),
            "confidence": round(min(0.95, 0.58 + min(0.32, len(comp) * 0.06)), 3),
        })
      return found

    ctas = _cluster_cells(cta_cells, "cta_button", max_area=4, min_cells=1)
    media = _cluster_cells(media_cells, "media_box", max_area=36, min_cells=2)
    regions.extend(ctas[:4])
    regions.extend(media[:4])

    # 5. 본문(main_content) 영역 추정
    if text_cells:
      xs = [x for x, _, _ in text_cells]
      ys = [y for _, y, _ in text_cells]
      regions.append({
          "type": "main_content",
          "bbox_norm": [
              round(min(xs) / self.cols, 3),
              round(min(ys) / self.rows, 3),
              round((max(xs) + 1) / self.cols, 3),
              round((max(ys) + 1) / self.rows, 3),
          ],
          "cells": len(text_cells),
          "confidence": round(min(0.95, 0.55 + len(text_cells) / (self.cols * mid_h) * 0.4), 3),
      })

    types = {r["type"] for r in regions}
    if "header_nav" in types and "main_content" in types:
      layout_type = "webpage_article"
    elif "media_box" in types and "cta_button" in types:
      layout_type = "interactive_ui"
    elif "main_content" in types:
      layout_type = "document_view"
    else:
      layout_type = "generic_screen"

    return {
        "layout_type": layout_type,
        "regions": regions,
        "region_types": sorted(types),
        "grid_cols": self.cols,
        "grid_rows": self.rows,
        "summary": f"{layout_type} ({len(regions)}개 영역: {', '.join(sorted(types))})",
    }


class VisualMemory:
  """이전 화면과 현재 화면의 지각적 변화량(MAD)과 변화 영역을 추적·저장한다."""

  def __init__(self, max_snapshots=30, sig_cols=16, sig_rows=12):
    self.max_snapshots = int(max_snapshots)
    self.sig_cols = int(sig_cols)
    self.sig_rows = int(sig_rows)
    self.snapshots = []

  def observe(self, frame, analysis=None, diff_threshold=14.0):
    sig = frame.luminance_signature(cols=self.sig_cols, rows=self.sig_rows)
    changed_ratio = 0.0
    mad = 0.0
    changed_regions = []
    screen_changed = False

    if self.snapshots and sig and self.snapshots[-1].get("sig"):
      prev_sig = self.snapshots[-1]["sig"]
      if len(prev_sig) == len(sig):
        diffs = [abs(a - b) for a, b in zip(sig, prev_sig)]
        mad = sum(diffs) / max(1, len(diffs))
        changed_pts = []
        for idx, d in enumerate(diffs):
          if d >= diff_threshold:
            ry = idx // self.sig_cols
            rx = idx % self.sig_cols
            changed_pts.append((rx, ry, d))
        changed_ratio = len(changed_pts) / max(1, len(diffs))
        screen_changed = changed_ratio >= 0.02 or mad >= 6.0
        if changed_pts:
          xs = [p[0] for p in changed_pts]
          ys = [p[1] for p in changed_pts]
          changed_regions.append({
              "bbox_norm": [
                  round(min(xs) / self.sig_cols, 3),
                  round(min(ys) / self.sig_rows, 3),
                  round((max(xs) + 1) / self.sig_cols, 3),
                  round((max(ys) + 1) / self.sig_rows, 3),
              ],
              "cell_count": len(changed_pts),
              "max_diff": round(max(p[2] for p in changed_pts), 2),
          })

    rec = {
        "ts": int(time.time()),
        "source": frame.source,
        "layout_type": (analysis or {}).get("layout_type", "unknown"),
        "region_types": (analysis or {}).get("region_types", []),
        "avg_brightness": round(frame.avg_brightness, 2),
        "sig": sig,
        "mad": round(mad, 3),
        "changed_ratio": round(changed_ratio, 4),
        "screen_changed": screen_changed,
        "changed_regions": changed_regions,
    }
    self.snapshots.append(rec)
    self.snapshots = self.snapshots[-self.max_snapshots :]
    return {
        "screen_changed": screen_changed,
        "mad": rec["mad"],
        "changed_ratio": rec["changed_ratio"],
        "changed_regions": changed_regions,
        "snapshot_count": len(self.snapshots),
    }

  def to_dict(self):
    return {
        "sig_cols": self.sig_cols,
        "sig_rows": self.sig_rows,
        "snapshots": list(self.snapshots)[-self.max_snapshots :],
    }

  @classmethod
  def from_dict(cls, data, max_snapshots=30):
    if not isinstance(data, dict):
      return cls(max_snapshots=max_snapshots)
    mem = cls(
        max_snapshots=max_snapshots,
        sig_cols=data.get("sig_cols", 16),
        sig_rows=data.get("sig_rows", 12),
    )
    if isinstance(data.get("snapshots"), list):
      mem.snapshots = data["snapshots"][-max_snapshots:]
    return mem


def extract_text_ocr(image_path):
  """선택형 OCR 백엔드(pytesseract/easyocr)가 설치돼 있으면 화면 텍스트를 읽는다."""
  if not os.path.isfile(image_path):
    return {"ok": False, "backend": None, "text": "", "reason": "file_not_found"}

  if _has_module("pytesseract") and _has_module("PIL"):
    try:
      import pytesseract
      from PIL import Image

      with Image.open(image_path) as img:
        txt = pytesseract.image_to_string(img, lang="kor+eng")
      return {"ok": True, "backend": "pytesseract", "text": txt.strip()}
    except Exception as e:
      return {"ok": False, "backend": "pytesseract", "text": "", "reason": str(e)}

  if _has_module("easyocr"):
    try:
      import easyocr

      reader = easyocr.Reader(["ko", "en"], gpu=False, verbose=False)
      lines = reader.readtext(image_path, detail=0)
      return {"ok": True, "backend": "easyocr", "text": " ".join(lines).strip()}
    except Exception as e:
      return {"ok": False, "backend": "easyocr", "text": "", "reason": str(e)}

  return {
      "ok": False,
      "backend": None,
      "text": "",
      "reason": "OCR 백엔드 미설치 (pip install pytesseract 또는 pip install easyocr)",
  }


def capture_screen(output_path="screen_capture.png"):
  """로컬 PC 모니터 화면을 캡처한다 (mss -> PIL.ImageGrab -> OS CLI 순서)."""
  os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
  if _has_module("mss"):
    try:
      import mss

      with mss.mss() as sct:
        sct.shot(mon=1, output=output_path)
      return {"ok": True, "backend": "mss", "path": output_path}
    except Exception as e:
      last_err = str(e)
  else:
    last_err = "mss 미설치"

  if _has_module("PIL"):
    try:
      from PIL import ImageGrab

      img = ImageGrab.grab()
      img.save(output_path)
      return {"ok": True, "backend": "pillow_imagegrab", "path": output_path}
    except Exception as e:
      last_err = str(e)

  os_name = platform.system().lower()
  try:
    if os_name == "darwin" and shutil.which("screencapture"):
      subprocess.run(["screencapture", "-x", output_path], check=True, timeout=10)
      return {"ok": True, "backend": "screencapture", "path": output_path}
    if os_name == "linux" and shutil.which("scrot"):
      subprocess.run(["scrot", output_path], check=True, timeout=10)
      return {"ok": True, "backend": "scrot", "path": output_path}
  except Exception as e:
    last_err = str(e)

  return {
      "ok": False,
      "backend": None,
      "path": None,
      "reason": f"화면 캡처 백엔드를 사용할 수 없습니다 ({last_err}). pip install mss pillow 권장.",
  }


def render_page_visually(url, output_path="rendered_page.png", timeout_ms=15000):
  """선택형 Playwright로 실제 렌더링된 웹페이지 스크린샷과 가시 요소 박스를 수집한다."""
  if not _has_module("playwright"):
    return {
        "ok": False,
        "backend": None,
        "reason": "playwright 미설치 (pip install playwright && playwright install chromium)",
    }
  from playwright.sync_api import sync_playwright

  os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
  with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(
        user_agent=USER_AGENT,
        viewport={"width": 1280, "height": 800},
    )
    page = ctx.new_page()
    try:
      page.goto(url, wait_until="networkidle", timeout=timeout_ms)
      page.screenshot(path=output_path, full_page=False)
      boxes = page.evaluate(
          """() => {
            const tags = ['header','nav','main','article','aside','footer','button','a','img','h1','p'];
            const out = [];
            for (const el of document.querySelectorAll(tags.join(','))) {
              const r = el.getBoundingClientRect();
              if (r.width >= 20 && r.height >= 12 && r.top < window.innerHeight && r.bottom > 0) {
                out.push({tag: el.tagName.toLowerCase(), x: Math.round(r.x), y: Math.round(r.y),
                          w: Math.round(r.width), h: Math.round(r.height),
                          text: (el.innerText || el.alt || '').trim().slice(0, 80)});
              }
              if (out.length >= 60) break;
            }
            return out;
          }"""
      )
      return {"ok": True, "backend": "playwright", "path": output_path, "dom_boxes": boxes}
    finally:
      browser.close()


def visual_to_perception_tokens(frame, analysis, diff_info=None, ocr_text=""):
  """시각 분석 결과를 learner/cognition/graph가 학습할 수 있는 구조화 토큰으로 변환한다."""
  tokens = [f"시각레이아웃_{analysis.get('layout_type', 'unknown')}"]
  tone = "밝은화면" if frame.avg_brightness >= 160 else ("어두운화면" if frame.avg_brightness <= 85 else "중간밝기")
  tokens.append(tone)
  for rtype in analysis.get("region_types", []):
    tokens.append(f"화면영역_{rtype}")
  if diff_info and diff_info.get("screen_changed"):
    tokens.append("화면변화감지")
  if ocr_text:
    for word in ocr_text.split()[:30]:
      clean = word.strip(".,!?;:\"'()[]")
      if len(clean) >= 2:
        tokens.append(clean)
  return tokens


def perceive_image(path, memory=None, run_ocr=True):
  """이미지 1장을 읽어 프레임 통계·레이아웃 영역·이전 화면 대비 변화·OCR 텍스트를 반환한다."""
  frame = load_visual_frame(path)
  analyzer = VisualLayoutAnalyzer()
  analysis = analyzer.analyze(frame)
  diff_info = memory.observe(frame, analysis=analysis) if memory is not None else None
  ocr_res = extract_text_ocr(path) if run_ocr else {"ok": False, "text": "", "backend": None}
  tokens = visual_to_perception_tokens(
      frame, analysis, diff_info=diff_info, ocr_text=ocr_res.get("text", "")
  )
  return {
      "frame": frame.to_summary_dict(),
      "layout": analysis,
      "diff": diff_info,
      "ocr": ocr_res,
      "perception_tokens": tokens,
  }


def main():
  p = argparse.ArgumentParser(description="Autonomous AI v6 시각/화면 인식 CLI")
  p.add_argument("--check", action="store_true", help="설치된 시각 백엔드 점검")
  p.add_argument("--image", type=str, default=None, help="분석할 이미지(.bmp/.ppm/.png) 경로")
  p.add_argument("--capture", type=str, default=None, help="모니터 화면 캡처 후 분석할 저장 경로")
  args = p.parse_args()

  if args.check or (not args.image and not args.capture):
    print(json.dumps(describe_capabilities(), ensure_ascii=False, indent=2))
    return
  mem = VisualMemory()
  target = args.image
  if args.capture:
    cap = capture_screen(args.capture)
    if not cap.get("ok"):
      print(json.dumps(cap, ensure_ascii=False, indent=2))
      return
    target = cap["path"]
  result = perceive_image(target, memory=mem, run_ocr=True)
  print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
  main()
