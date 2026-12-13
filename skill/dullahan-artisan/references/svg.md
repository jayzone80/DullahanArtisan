# SVG Validator & Rasterizer (`.svg`)

Zero-dependency SVG validator and 4-subscanline anti-aliased RGBA PNG rasterizer.

---

## Supported Subset

- **Root**: `<svg viewBox="x y w h" [width="w"] [height="h"]>` (`viewBox` or positive `width`+`height` required; missing `viewBox` emits a warning).
- **Shapes**: `<rect x y width height rx ry>`, `<circle cx cy r>`, `<ellipse cx cy rx ry>`, `<line x1 y1 x2 y2>`, `<polyline points>`, `<polygon points>`, `<path d="M L H V C S Q T A Z">` (absolute & relative commands).
- **Structure**: `<g>`, `<defs>`, `<use href="#id" [xlink:href] [x] [y]>`, `<clipPath id [clipPathUnits]>`.
- **Paint & Style**: `fill`, `stroke`, `fill-opacity`, `stroke-opacity`, `opacity`, `fill-rule` (`nonzero`|`evenodd`), `visibility`/`display`, inline `style="..."`.
  - Color formats: `#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`, `rgb()`, `rgba()`, CSS named colors, `currentColor`, `none`, `url(#grad_id)`.
- **Stroke**: `stroke-width`, `stroke-linecap` (`butt`|`round`|`square`), `stroke-linejoin` (`miter`|`round`|`bevel`), `stroke-miterlimit`, `stroke-dasharray`, `stroke-dashoffset`.
- **Gradients**: `<linearGradient x1 y1 x2 y2>`, `<radialGradient cx cy r fx fy>`, `gradientUnits` (`objectBoundingBox`|`userSpaceOnUse`), `gradientTransform`, `spreadMethod` (`pad`|`reflect`|`repeat`), `href`/`xlink:href` inheritance, `<stop offset stop-color stop-opacity>`.
- **Filters**: `<filter id>` supporting `<feGaussianBlur stdDeviation>` (with optional `<feMerge>` + `SourceGraphic`) and `<feDropShadow dx dy stdDeviation flood-color flood-opacity>`.
- **Transforms**: `translate`, `scale`, `rotate(deg [cx cy])`, `skewX`, `skewY`, `matrix`.
- **Unsupported elements**: `<text>` emits a validation warning and is skipped during rasterization.

---

## CLI Flags & Outputs

```sh
artisan svg <file.svg> [-o <out.png>] [--preview <qa.png>]
            [--size WxH] [--scale S] [--bg "#hex"|checker]
            [--9slice T,R,B,L] [--grid] [--hud 0|1] [--bleed 0|1]
```

- `-o <out.png>`: exports transparent RGBA PNG.
- `--bleed 1` (default): applies transparent-edge RGB alpha-bleed so GPU bilinear filtering does not sample black fringes at alpha edges (`--bleed 0` disables).
- `--size WxH` / `--scale S`: target pixel size or multiplier over `viewBox`.
- `--preview <qa.png>`: renders a QA sheet with background (`--bg checker` default or `--bg "#hex"`), `viewBox` frame, HUD telemetry (`--hud 0|1`), optional `--grid`, and optional `--9slice T,R,B,L` inset guides.
- Validation warns if geometry extends outside the `viewBox` (beyond `max(1.5, 0.5% of viewBox)`), if no renderable shapes exist, or if `url(#id)` / `<use>` references are broken.
- Standalone validation: `artisan validate <file.svg>`.
