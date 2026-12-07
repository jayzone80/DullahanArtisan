import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { Pass } from 'three/addons/postprocessing/Pass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ============================================================================
// Natsuyama Line — Bright Sunny Studio Ghibli Countryside Handcar Railway Demo
// 100% of 3D models, PBR textures, heightmap, rigged NPC, piano audio & UI
// compiled directly from plaintext DSLs by Dullahan Artisan (`artisan`).
// ============================================================================

const TERRAIN_W = 360;
const TERRAIN_H = 52;
const TERRAIN_D = 360;
const TERRAIN_SEGS = 240;         // Smooth 240x240 heightfield with exact spline grading!
const WATER_Y = 7.40;             // Sparkling turquoise mountain river level
const TRACK_Y_BASE = 14.10;       // Track level (~6.7m above turquoise river under arched viaduct!)
const GAUGE = 1.10;
const WHEEL_RADIUS = 0.24;

const SUN_POS = new THREE.Vector3(-82, 118, -92);
const SUN_DIR = SUN_POS.clone().normalize();
const CAMERA_MODES = ['Chase', 'Rider POV', 'Side Scenic', 'Orbit'];

// --- DOM References ---
const canvas = document.getElementById('scene-canvas');
const loadingScreen = document.getElementById('loading-screen');
const loadingText = document.getElementById('loading-text');
const loadingBar = document.getElementById('loading-bar');
const startOverlay = document.getElementById('start-overlay');
const pauseOverlay = document.getElementById('pause-overlay');
const hud = document.getElementById('hud');
const landmarkNameEl = document.getElementById('landmark-name');
const landmarkDetailEl = document.getElementById('landmark-detail');
const labelCam = document.getElementById('label-cam');
const btnInspector = document.getElementById('btn-inspector');
const inspectorPanel = document.getElementById('inspector-panel');
const btnSettings = document.getElementById('btn-settings');
const settingsPanel = document.getElementById('settings-panel');
const toastEl = document.getElementById('toast');
const speedValEl = document.getElementById('speed-val');
const pumpFillEl = document.getElementById('pump-fill');
const statFpsEl = document.getElementById('stat-fps');
const statDrawsEl = document.getElementById('stat-draws');
const statTrisEl = document.getElementById('stat-tris');
const statLodsEl = document.getElementById('stat-lods');
const statSocketsEl = document.getElementById('stat-sockets');

// --- Live Graphics & Post-FX Settings (Laptop-Friendly Low/Medium/High Presets!) ---
const gfx = {
  preset: 'high',
  agx: true,
  ssao: true,
  ssgi: true,
  dof: true,
  bloom: true,
  resScale: 1.0,
  grassRange: 1.0,
  ssaoTaps: 12,
};

// --- Renderer, Scene, Camera & Post-Processing (Bright Sunny Summer Afternoon + AgX!) ---
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
const baseDpr = Math.min(window.devicePixelRatio, 2);
renderer.setPixelRatio(baseDpr * gfx.resScale);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.info.autoReset = false;

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2('#a6d8f5', 0.00145);

// Slightly longer cinematic focal length (46 deg FOV) compresses distant mountains & cumulus clouds!
const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.15, 920);

// Dedicated read-only scene HDR + Hardware Depth target (100% eliminates FBO feedback loops
// so BOTH SSAO/SSGI and Optical DOF can sample hardware depth simultaneously with zero extra draws!)
const initDpr = renderer.getPixelRatio();
const rtW = Math.max(1, Math.floor(window.innerWidth * initDpr));
const rtH = Math.max(1, Math.floor(window.innerHeight * initDpr));
const rtScene = new THREE.WebGLRenderTarget(rtW, rtH, {
  type: THREE.HalfFloatType,
  depthTexture: new THREE.DepthTexture(rtW, rtH, THREE.UnsignedIntType),
});

class SceneCapturePass extends Pass {
  constructor(scn, cam, target) {
    super();
    this.scn = scn;
    this.cam = cam;
    this.target = target;
    this.needsSwap = false;
  }
  render(rend) {
    rend.setRenderTarget(this.target);
    rend.clear(true, true, true);
    rend.render(this.scn, this.cam);
  }
}

const composer = new EffectComposer(
  renderer,
  new THREE.WebGLRenderTarget(rtW, rtH, { type: THREE.HalfFloatType, depthBuffer: false })
);
composer.setPixelRatio(initDpr);
composer.addPass(new SceneCapturePass(scene, camera, rtScene));

// Combined Single-Pass Depth-Reconstructed Horizon SSAO + Single-Bounce Color-Bleed SSGI!
// Reconstructs discontinuity-aware normals directly from rtScene.depthTexture (zero extra scene draws!).
const ssaoGiPass = new ShaderPass({
  uniforms: {
    tDiffuse:     { value: null },
    tSceneColor:  { value: null },
    tDepth:       { value: null },
    uResolution:  { value: new THREE.Vector2(rtW, rtH) },
    uInvProj:     { value: camera.projectionMatrixInverse.clone() },
    uSsaoOn:      { value: 1.0 },
    uSsgiOn:      { value: 1.0 },
    uTapCount:    { value: 12.0 },
  },
  vertexShader: `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    uniform sampler2D tSceneColor;
    uniform sampler2D tDepth;
    uniform vec2 uResolution;
    uniform mat4 uInvProj;
    uniform float uSsaoOn;
    uniform float uSsgiOn;
    uniform float uTapCount;
    varying vec2 vUv;

    vec3 getViewPos(vec2 uv) {
      float d = texture2D(tDepth, uv).x;
      vec4 ndc = vec4(uv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
      vec4 vp = uInvProj * ndc;
      return vp.xyz / vp.w;
    }

    void main() {
      vec4 base = texture2D(tSceneColor, vUv);
      if (uSsaoOn < 0.5 && uSsgiOn < 0.5) {
        gl_FragColor = base;
        return;
      }

      vec3 P = getViewPos(vUv);
      float distCam = -P.z;
      // Skip sky & ultra-distant mountain rings smoothly (zero work on sky pixels!)
      if (distCam > 140.0 || distCam < 0.2) {
        gl_FragColor = base;
        return;
      }
      float distFade = 1.0 - smoothstep(85.0, 138.0, distCam);

      // Discontinuity-aware view-space normal reconstruction (avoids dark silhouette outlines!)
      vec2 texel = 1.0 / uResolution;
      vec3 pL = getViewPos(vUv - vec2(texel.x, 0.0));
      vec3 pR = getViewPos(vUv + vec2(texel.x, 0.0));
      vec3 pD = getViewPos(vUv - vec2(0.0, texel.y));
      vec3 pU = getViewPos(vUv + vec2(0.0, texel.y));
      vec3 dX = (abs(pR.z - P.z) < abs(P.z - pL.z)) ? (pR - P) : (P - pL);
      vec3 dY = (abs(pU.z - P.z) < abs(P.z - pD.z)) ? (pU - P) : (P - pD);
      vec3 N = normalize(cross(dX, dY));

      // Per-pixel interleaved gradient spiral rotation (smooth, zero banding!)
      float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
      float baseAng = ign * 6.2831853;

      // Adaptive screen-space sampling radius (~2.8m world reach for crisp AO crevices & lush GI bounce)
      float maxPx = clamp(280.0 / max(distCam, 2.2), 14.0, 54.0);
      float aoRadM = clamp(distCam * 0.115, 1.15, 3.4);
      float giRadM = clamp(distCam * 0.24,  2.4,  6.8);

      float occ = 0.0;
      vec3 giAccum = vec3(0.0);
      float taps = max(6.0, uTapCount);

      for (int i = 0; i < 12; i++) {
        if (float(i) >= taps) break;
        float fi = (float(i) + 0.5) / taps;
        float rPx = (0.12 + fi * fi * 0.88) * maxPx;
        float ang = baseAng + float(i) * 2.3999632; // Golden-angle spiral distribution!
        vec2 suv = clamp(vUv + vec2(cos(ang), sin(ang)) * texel * rPx, vec2(0.001), vec2(0.999));

        vec3 sPos = getViewPos(suv);
        vec3 V = sPos - P;
        float d = length(V);
        if (d < 0.025) continue;
        vec3 dir = V / d;
        float ndv = dot(N, dir);

        if (uSsaoOn > 0.5) {
          float range = smoothstep(aoRadM * 1.45, aoRadM * 0.08, d);
          occ += max(0.0, ndv - 0.06) * range;
        }

        if (uSsgiOn > 0.5 && ndv > 0.04 && d < giRadM) {
          vec3 sCol = texture2D(tSceneColor, suv).rgb;
          float sLum = dot(sCol, vec3(0.299, 0.587, 0.114));
          // Bounce sunlit meadow greens, warm terracotta bricks & turquoise river light onto neighbors!
          float wGi = max(0.0, ndv) * smoothstep(giRadM, 0.25, d) * smoothstep(0.10, 0.82, sLum);
          giAccum += min(sCol, vec3(2.4)) * wGi;
        }
      }

      vec3 col = base.rgb;
      if (uSsaoOn > 0.5) {
        float ao = pow(clamp(1.0 - (occ / taps) * 3.65 * distFade, 0.0, 1.0), 1.35);
        // Distinct, grounded Studio Ghibli cool-indigo crevice occlusion (visibly anchors walls, ties & arches!)
        vec3 aoTint = mix(vec3(0.24, 0.30, 0.42), vec3(1.0), ao);
        col *= aoTint;
      }

      if (uSsgiOn > 0.5) {
        vec3 gi = (giAccum / taps) * distFade;
        // Soft chromatic bounce radiance modulated gently by local surface reflectance
        vec3 bounce = gi * (vec3(0.34) + min(base.rgb, vec3(1.0)) * 0.54);
        col += bounce * 0.54;
      }

      gl_FragColor = vec4(col, base.a);
    }
  `,
});
// Bind live RenderTarget textures AFTER ShaderPass construction (UniformsUtils.clone breaks RT textures!)
ssaoGiPass.uniforms.tSceneColor.value = rtScene.texture;
ssaoGiPass.uniforms.tDepth.value      = rtScene.depthTexture;
composer.addPass(ssaoGiPass);

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  0.22,
  0.65,
  1.16
);
composer.addPass(bloomPass);

// Painterly Ghibli Film & True Depth-Buffer Optical Bokeh DOF Pass!
// Reads read-only rtScene.depthTexture so foreground/midground stay tack-sharp while distant hills
// & aerial-perspective mountain ranges melt into creamy hand-painted Miyazaki soft-focus!
const ghibliFilmPass = new ShaderPass({
  uniforms: {
    tDiffuse:    { value: null },
    tDepth:      { value: null },
    uResolution: { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
    uCameraNear: { value: camera.near },
    uCameraFar:  { value: camera.far },
    uDofOn:      { value: 1.0 },
  },
  vertexShader: `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    uniform sampler2D tDiffuse;
    uniform sampler2D tDepth;
    uniform vec2 uResolution;
    uniform float uCameraNear;
    uniform float uCameraFar;
    uniform float uDofOn;
    varying vec2 vUv;

    float readViewZ(vec2 uv) {
      float z = texture2D(tDepth, uv).x;
      float ndc = z * 2.0 - 1.0;
      return (2.0 * uCameraNear * uCameraFar) / (uCameraFar + uCameraNear - ndc * (uCameraFar - uCameraNear));
    }

    // Optical circle-of-confusion radius in CSS pixels from real camera distance!
    float calcCoC(float viewZ) {
      float nearBlur = smoothstep(3.8, 1.2, viewZ) * 2.2;
      float hillBlur = smoothstep(78.0, 185.0, viewZ) * 3.1;
      float mtnBlur  = smoothstep(170.0, 380.0, viewZ) * 3.8;
      float isSky    = smoothstep(540.0, 720.0, viewZ);
      float farBlur  = mix(hillBlur + mtnBlur, 3.6, isSky);
      return max(0.42, max(nearBlur, farBlur));
    }

    void main() {
      vec4 center = texture2D(tDiffuse, vUv);
      vec3 col = center.rgb;

      if (uDofOn > 0.5) {
        vec2 texel = 1.0 / uResolution;
        float centerZ = readViewZ(vUv);
        float coc = calcCoC(centerZ);

        vec2 offs[16];
        offs[ 0] = vec2( 1.000,  0.000);
        offs[ 1] = vec2( 0.707,  0.707);
        offs[ 2] = vec2( 0.000,  1.000);
        offs[ 3] = vec2(-0.707,  0.707);
        offs[ 4] = vec2(-1.000,  0.000);
        offs[ 5] = vec2(-0.707, -0.707);
        offs[ 6] = vec2( 0.000, -1.000);
        offs[ 7] = vec2( 0.707, -0.707);
        offs[ 8] = vec2( 0.480,  0.200);
        offs[ 9] = vec2( 0.200,  0.480);
        offs[10] = vec2(-0.200,  0.480);
        offs[11] = vec2(-0.480,  0.200);
        offs[12] = vec2(-0.480, -0.200);
        offs[13] = vec2(-0.200, -0.480);
        offs[14] = vec2( 0.200, -0.480);
        offs[15] = vec2( 0.480, -0.200);

        vec3 dofSum = center.rgb * 1.4;
        float wSum = 1.4;
        vec3 glowSum = vec3(0.0);

        for (int i = 0; i < 16; i++) {
          vec2 suv = clamp(vUv + offs[i] * texel * coc, vec2(0.001), vec2(0.999));
          vec3 s = texture2D(tDiffuse, suv).rgb;
          float sZ = readViewZ(suv);

          float fgBlock = (centerZ > 105.0 && sZ < centerZ - 22.0 && sZ < 95.0) ? 0.05 : 1.0;
          float bgBlock = (centerZ < 75.0 && sZ > centerZ + 35.0) ? 0.18 : 1.0;
          float w = fgBlock * bgBlock;

          dofSum += s * w;
          wSum += w;

          float lum = dot(s, vec3(0.299, 0.587, 0.114));
          glowSum += s * smoothstep(0.70, 1.18, lum);
        }

        vec3 dofCol = dofSum / wSum;
        float blendAmt = clamp(smoothstep(0.35, 1.85, coc) * 0.92 + 0.16, 0.0, 0.96);
        col = mix(center.rgb, dofCol, blendAmt);
        col += (glowSum / 16.0) * vec3(1.04, 1.00, 0.90) * 0.075;
      }

      // Perceptual vibrancy boost (restores vivid sunlit summer color richness under AgX!)
      float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
      col = mix(vec3(luma), col, 1.18);

      // Subtle warm cinematic lens vignette framing the summer vista
      vec2 vc = vUv - 0.5;
      float vig = 1.0 - dot(vc, vc) * 0.20;
      col *= clamp(vig, 0.88, 1.0);

      gl_FragColor = vec4(col, center.a);
    }
  `,
});
ghibliFilmPass.uniforms.tDepth.value = rtScene.depthTexture;
composer.addPass(ghibliFilmPass);
composer.addPass(new OutputPass());

// --- Radiant Summer Sunlight + Sky/Meadow Hemisphere Fill ---
const hemiLight = new THREE.HemisphereLight('#a6d8ff', '#6c9248', 1.28);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight('#fff7e2', 2.65);
sunLight.position.copy(SUN_POS);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(2048, 2048);
sunLight.shadow.camera.near = 20;
sunLight.shadow.camera.far = 360;
const shadowBounds = 115;
sunLight.shadow.camera.left = -shadowBounds;
sunLight.shadow.camera.right = shadowBounds;
sunLight.shadow.camera.top = shadowBounds;
sunLight.shadow.camera.bottom = -shadowBounds;
sunLight.shadow.bias = -0.0004;
sunLight.shadow.normalBias = 0.04;
scene.add(sunLight);

// ============================================================================
// 1. Painterly Studio Ghibli Sky & Volumetric Fluffy Cumulus Cloud Shader
//    (Deep summer cerulean blue + towering sunlit white cumulus clouds with
//     warm ivory sunlit crowns and soft periwinkle-lavender volumetric shadows!)
// ============================================================================
const skyUniforms = {
  uTime: { value: 0 },
  uSunDir: { value: SUN_DIR.clone() },
};

const skyMesh = new THREE.Mesh(
  new THREE.SphereGeometry(780, 48, 32),
  new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: skyUniforms,
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uSunDir;
      varying vec3 vDir;

      float hash21(vec2 p) {
        p = fract(p * vec2(127.1, 311.7));
        p += dot(p, p + 34.53);
        return fract(p.x * p.y);
      }

      float vnoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
          mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      float fbm3(vec2 p) {
        float v = 0.0;
        float a = 0.55;
        mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
        for (int i = 0; i < 3; i++) {
          v += a * vnoise(p);
          p = m * p * 2.05 + vec2(5.2, 1.3);
          a *= 0.48;
        }
        return v;
      }

      // Paint ONE sculpted 3D-shaded spherical cumulus puff bulb (composited back-to-front!)
      // Gives true Miyazaki overlapping round cauliflower bulbs with sunlit ivory crowns & lavender bellies!
      void paintPuff(inout vec4 acc, vec2 uv, vec2 c, vec2 rad, float seed, vec3 sun3D, float bottomFlat) {
        vec2 rel = (uv - c) / rad;
        float r2 = dot(rel, rel);
        if (r2 > 1.75) return;

        // Soft organic cotton edge ruffle (crisp round silhouette, zero spiky noise!)
        float ruffle = (fbm3(uv * 9.5 + vec2(seed * 4.1, -seed * 2.7)) - 0.5) * 0.17;
        float dist = sqrt(r2) - 1.0 + ruffle;
        if (bottomFlat > 0.0) {
          dist = max(dist, (bottomFlat - uv.y) * 5.6);
        }

        float a = smoothstep(0.032, -0.032, dist);
        if (a <= 0.001) return;

        // True 3D spherical hemisphere normal per puff bulb!
        vec2 clRel = rel / max(1.0, sqrt(r2));
        float nz = sqrt(max(0.02, 1.0 - dot(clRel, clRel) * 0.90));
        vec3 N = normalize(vec3(clRel.x * 0.95, clRel.y * 0.98, nz));

        // 3D sunlight sculpting + crisp painterly cauliflower shading steps!
        float ndl = dot(N, sun3D);
        float tex = (fbm3(uv * 11.5 + vec2(seed * 7.3, seed * 3.1)) - 0.5) * 0.18;
        float lit = clamp(smoothstep(-0.35, 0.78, ndl + tex) * 0.80 + smoothstep(-0.38, 0.68, N.y) * 0.24, 0.0, 1.0);

        // Concept-matched Studio Ghibli cloud palette:
        // Rich periwinkle-lavender shadow belly -> crisp luminous white -> warm sunlit butter-cream top!
        vec3 colShadow = vec3(0.42, 0.54, 0.80);
        vec3 colMid    = vec3(0.90, 0.93, 0.98);
        vec3 colSun    = vec3(1.00, 0.97, 0.84);

        vec3 pCol = mix(colShadow, colMid, smoothstep(0.18, 0.54, lit));
        pCol = mix(pCol, colSun, smoothstep(0.50, 0.86, lit));
        // Sunlit warm cream rim highlight on sun-facing top silhouette
        float rim = smoothstep(0.03, -0.13, dist) * (1.0 - smoothstep(-0.13, -0.32, dist)) * smoothstep(0.42, 0.90, lit);
        pCol += vec3(1.0, 0.96, 0.80) * rim * 0.24;

        // Back-to-front painter's compositing so foreground puffs overlap & sculpt depth cleanly!
        acc.rgb = mix(acc.rgb, pCol, a);
        acc.a = max(acc.a, a);
      }

      // Towering Multi-Bulb Miyazaki Horizon Cumulus Formation (14 sculpted overlapping 3D puffs!)
      vec4 evalTowerCloud(vec2 uv, float seed, vec3 sun3D) {
        vec4 acc = vec4(0.0);
        float flip = (fract(seed * 3.7) > 0.5) ? 1.0 : -1.0;
        vec2 p = vec2(uv.x * flip, uv.y);
        vec3 s3 = normalize(vec3(sun3D.x * flip, sun3D.y, sun3D.z));

        // Back layer: giant swelling anvil crowns rising boldly into the deep cerulean blue sky!
        paintPuff(acc, p, vec2(-0.18, 0.60), vec2(0.27, 0.26), seed + 1.1, s3, -1.0);
        paintPuff(acc, p, vec2( 0.14, 0.56), vec2(0.25, 0.24), seed + 2.3, s3, -1.0);
        paintPuff(acc, p, vec2(-0.04, 0.74), vec2(0.22, 0.21), seed + 3.7, s3, -1.0);
        paintPuff(acc, p, vec2( 0.28, 0.46), vec2(0.18, 0.17), seed + 3.9, s3, -1.0);

        // Mid layer: broad billowing shoulder domes & asymmetric trailing side tower
        paintPuff(acc, p, vec2(-0.54, 0.28), vec2(0.26, 0.21), seed + 4.2, s3, 0.02);
        paintPuff(acc, p, vec2( 0.44, 0.30), vec2(0.25, 0.22), seed + 5.1, s3, 0.02);
        paintPuff(acc, p, vec2(-0.28, 0.38), vec2(0.28, 0.25), seed + 6.4, s3, 0.02);
        paintPuff(acc, p, vec2( 0.16, 0.36), vec2(0.27, 0.24), seed + 7.8, s3, 0.02);
        paintPuff(acc, p, vec2( 0.72, 0.16), vec2(0.20, 0.15), seed + 8.5, s3, 0.02);
        paintPuff(acc, p, vec2(-0.76, 0.14), vec2(0.19, 0.14), seed + 9.2, s3, 0.02);

        // Foreground sculptural round bulbs (creates unmistakable concept-art layered depth!)
        paintPuff(acc, p, vec2(-0.42, 0.15), vec2(0.24, 0.16), seed + 10.1, s3, 0.02);
        paintPuff(acc, p, vec2(-0.06, 0.19), vec2(0.28, 0.18), seed + 11.4, s3, 0.02);
        paintPuff(acc, p, vec2( 0.32, 0.15), vec2(0.24, 0.16), seed + 12.7, s3, 0.02);
        paintPuff(acc, p, vec2( 0.02, 0.46), vec2(0.23, 0.20), seed + 13.9, s3, -1.0);
        return acc;
      }

      // Detached Floating Upper-Sky Fluffy Cumulus Cloud (like the concept image's top-right cloud!)
      vec4 evalFloatingCloud(vec2 uv, float seed, vec3 sun3D) {
        vec4 acc = vec4(0.0);
        paintPuff(acc, uv, vec2(-0.34, 0.07), vec2(0.25, 0.18), seed + 1.0, sun3D, -1.0);
        paintPuff(acc, uv, vec2( 0.36, 0.09), vec2(0.24, 0.18), seed + 2.0, sun3D, -1.0);
        paintPuff(acc, uv, vec2(-0.06, 0.24), vec2(0.29, 0.22), seed + 3.0, sun3D, -1.0);
        paintPuff(acc, uv, vec2( 0.22, 0.21), vec2(0.24, 0.19), seed + 4.0, sun3D, -1.0);
        paintPuff(acc, uv, vec2(-0.18, 0.02), vec2(0.26, 0.16), seed + 5.0, sun3D, -1.0);
        paintPuff(acc, uv, vec2( 0.12, 0.03), vec2(0.27, 0.17), seed + 6.0, sun3D, -1.0);
        paintPuff(acc, uv, vec2( 0.54, 0.02), vec2(0.17, 0.13), seed + 7.0, sun3D, -1.0);
        paintPuff(acc, uv, vec2(-0.54, 0.01), vec2(0.16, 0.12), seed + 8.0, sun3D, -1.0);
        return acc;
      }

      float angDiff(float a, float b) {
        return atan(sin(a - b), cos(a - b));
      }

      void main() {
        vec3 d = normalize(vDir);
        vec3 sun = normalize(uSunDir);
        float h = clamp(d.y, 0.0, 1.0);
        float sunDot = max(dot(d, sun), 0.0);

        // 1. Concept-Matched Deep Cerulean Blue RIGHT inside the 46-deg viewport!
        //    (Lower transition band so rich Miyazaki royal blue dominates the upper sky!)
        vec3 zenith  = vec3(0.02, 0.16, 0.58); // Deep royal Miyazaki sapphire zenith!
        vec3 upper   = vec3(0.05, 0.30, 0.78); // Rich vivid cerulean blue (visible right in frame!)
        vec3 lower   = vec3(0.18, 0.56, 0.92); // Crisp bright summer azure
        vec3 horizon = vec3(0.58, 0.84, 0.98); // Clean sunlit sky-blue horizon

        vec3 col = mix(horizon, lower, smoothstep(0.0, 0.10, h));
        col = mix(col, upper, smoothstep(0.09, 0.27, h));
        col = mix(col, zenith, smoothstep(0.25, 0.58, h));

        // Warm sunlit atmospheric corona & solar disc
        col += vec3(1.0, 0.95, 0.78) * pow(sunDot, 7.0) * 0.16;
        col += vec3(1.0, 0.98, 0.88) * pow(sunDot, 180.0) * 0.95;

        float ang = atan(d.z, d.x);
        float sunAng = atan(sun.z, sun.x);
        float drift = uTime * 0.0028;

        // 2. Six Distinct Towering Multi-Bulb Cumulus Castles Framed by Deep Blue Sky!
        if (d.y > -0.02 && d.y < 0.68) {
          float bAng[6];
          bAng[0] = -1.28; // North-East behind the Curved Stone Viaduct!
          bAng[1] = -0.18; // East behind the Red Brick Wall & Ridge!
          bAng[2] =  0.82; // South-East behind Natsuyama Station!
          bAng[3] =  1.92; // South-West behind the Crossing & Farmhouse!
          bAng[4] =  2.88; // West horizon!
          bAng[5] = -2.28; // North-West behind the Torii Shrine!

          float bScale[6];
          bScale[0] = 0.38;
          bScale[1] = 0.34;
          bScale[2] = 0.37;
          bScale[3] = 0.35;
          bScale[4] = 0.33;
          bScale[5] = 0.36;

          float bY[6];
          bY[0] = 0.07;
          bY[1] = 0.06;
          bY[2] = 0.07;
          bY[3] = 0.06;
          bY[4] = 0.07;
          bY[5] = 0.07;

          for (int i = 0; i < 6; i++) {
            float da = angDiff(ang, bAng[i] + drift);
            if (abs(da) < bScale[i] * 1.10) {
              vec2 uv = vec2(da / bScale[i], (h - bY[i]) / (bScale[i] * 0.90));
              if (uv.y > -0.06 && uv.y < 1.05) {
                vec3 s3 = normalize(vec3(sin(sunAng - bAng[i]) * 0.65 + 0.25, 0.72, 0.45));
                vec4 c = evalTowerCloud(uv, float(i + 1) * 2.17, s3);
                if (c.a > 0.001) {
                  // Gentle horizon mist along bottom condensation line
                  c.rgb = mix(horizon, c.rgb, smoothstep(0.03, 0.13, h));
                  col = mix(col, c.rgb, c.a * 0.99);
                }
              }
            }
          }
        }

        // 3. Five Crisp Detached Floating Fluffy Cumulus Clouds in the Deep Blue Upper Frame!
        if (d.y > 0.14 && d.y < 0.65) {
          float fAng[5];
          fAng[0] = -0.74;
          fAng[1] =  0.32;
          fAng[2] =  1.38;
          fAng[3] =  2.42;
          fAng[4] = -1.80;

          float fY[5];
          fY[0] = 0.28;
          fY[1] = 0.26;
          fY[2] = 0.29;
          fY[3] = 0.27;
          fY[4] = 0.28;

          for (int i = 0; i < 5; i++) {
            float da = angDiff(ang, fAng[i] + drift * 1.45);
            if (abs(da) < 0.34) {
              vec2 uv = vec2(da / 0.27, (h - fY[i]) / 0.19);
              if (uv.y > -0.35 && uv.y < 0.60) {
                vec3 s3 = normalize(vec3(sin(sunAng - fAng[i]) * 0.60 + 0.20, 0.78, 0.42));
                vec4 fc = evalFloatingCloud(uv, float(i + 10) * 3.13, s3);
                if (fc.a > 0.001) {
                  col = mix(col, fc.rgb, fc.a * 0.98);
                }
              }
            }
          }
        }

        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
);
scene.add(skyMesh);

// ============================================================================
// 1B. Distant Layered Japanese Mountain Ranges (Aerial-Perspective Color Shift!)
//     Three concentric sculptural mountain rings beyond the 360m valley that fade
//     gracefully from sunlit emerald-jade -> misty teal-blue -> dreamy lavender-azure!
// ============================================================================
function buildDistantMountains() {
  const layers = [
    {
      radius: 225,
      width: 65,
      baseY: -10,
      peakH: 64,
      seed: 1.7,
      sunCol: new THREE.Color('#479464'),
      shaCol: new THREE.Color('#2c6b60'),
      hazeMix: 0.14,
    },
    {
      radius: 315,
      width: 95,
      baseY: -14,
      peakH: 96,
      seed: 4.3,
      sunCol: new THREE.Color('#5294a6'),
      shaCol: new THREE.Color('#396988'),
      hazeMix: 0.36,
    },
    {
      radius: 425,
      width: 130,
      baseY: -18,
      peakH: 132,
      seed: 8.1,
      sunCol: new THREE.Color('#7aadcf'),
      shaCol: new THREE.Color('#5c89b6'),
      hazeMix: 0.58,
    },
  ];

  const ridgeNoise = (a, s) =>
    Math.sin(a * 3.0 + s) * 0.34 +
    Math.sin(a * 5.0 - s * 1.7) * 0.26 +
    Math.sin(a * 9.0 + s * 2.9) * 0.18 +
    Math.sin(a * 15.0 - s * 0.8) * 0.10 +
    0.55;

  for (const cfg of layers) {
    const segA = 160;
    const segR = 8;
    const positions = [];
    const indices = [];

    for (let ia = 0; ia <= segA; ia++) {
      const ang = (ia / segA) * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const hPeak = Math.max(0.18, ridgeNoise(ang, cfg.seed));

      for (let ir = 0; ir <= segR; ir++) {
        const fr = ir / segR; // 0 = inner foot, 0.48 = ridge crest, 1 = outer drop
        const r = cfg.radius + (fr - 0.45) * cfg.width;
        const prof = Math.sin(fr * Math.PI); // Smooth bell mountain cross-section
        const rib = 1.0 + Math.sin(ang * 17.0 + fr * 5.0 + cfg.seed) * 0.11 + Math.sin(ang * 31.0 - fr * 8.0) * 0.05;
        const y = cfg.baseY + Math.pow(prof, 1.12) * cfg.peakH * hPeak * rib;
        positions.push(ca * r, y, sa * r);
      }
    }

    const ringStride = segR + 1;
    for (let ia = 0; ia < segA; ia++) {
      for (let ir = 0; ir < segR; ir++) {
        const a = ia * ringStride + ir;
        const b = (ia + 1) * ringStride + ir;
        // Outward/upward facing winding so mountain slopes catch true sunlit vs shadowed ridges!
        indices.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();

    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uSunDir: { value: SUN_DIR.clone() },
        uSunCol: { value: cfg.sunCol },
        uShaCol: { value: cfg.shaCol },
        uHorizonCol: { value: new THREE.Color('#9cd4f5') },
        uHazeMix: { value: cfg.hazeMix },
      },
      vertexShader: `
        varying vec3 vWorldPos;
        varying vec3 vWorldNrm;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldPos = wp.xyz;
          vWorldNrm = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        uniform vec3 uSunDir;
        uniform vec3 uSunCol;
        uniform vec3 uShaCol;
        uniform vec3 uHorizonCol;
        uniform float uHazeMix;
        varying vec3 vWorldPos;
        varying vec3 vWorldNrm;

        void main() {
          vec3 N = normalize(vWorldNrm);
          float ndl = smoothstep(-0.15, 0.72, dot(N, normalize(uSunDir)));
          vec3 col = mix(uShaCol, uSunCol, ndl);

          // Aerial perspective: both distance from camera AND low valley mist shift color softly blue!
          float dist = length(vWorldPos - cameraPosition);
          float distFade = smoothstep(180.0, 520.0, dist);
          float baseMist = 1.0 - smoothstep(6.0, 52.0, vWorldPos.y);
          float mist = clamp(uHazeMix * 0.45 + distFade * 0.34 + baseMist * 0.38, 0.0, 0.84);
          col = mix(col, uHorizonCol, mist);

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    const mMesh = new THREE.Mesh(geo, mat);
    mMesh.renderOrder = -1;
    scene.add(mMesh);
  }
}
buildDistantMountains();

// ============================================================================
// 2. Organic Shimmering Turquoise River Water Shader
// ============================================================================
const waterUniforms = {
  uTime: { value: 0 },
  uSunDir: { value: SUN_DIR.clone() },
};

const waterMesh = new THREE.Mesh(
  new THREE.PlaneGeometry(TERRAIN_W * 1.02, TERRAIN_D * 1.02, 1, 1),
  new THREE.ShaderMaterial({
    transparent: true,
    uniforms: waterUniforms,
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uSunDir;
      varying vec3 vWorldPos;

      float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }

      float noise2(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
          mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
          f.y
        );
      }

      void main() {
        vec2 flowDir = vec2(0.55, 0.83);
        vec2 p = vWorldPos.xz * 0.14;
        float t = uTime * 0.55;

        float n1 = noise2(p * 1.4 + flowDir * t);
        float n2 = noise2(p * 3.1 - vec2(flowDir.y, -flowDir.x) * t * 0.7 + vec2(n1 * 1.4));
        float n3 = noise2(p * 6.2 + flowDir * t * 1.45);
        float wave = n1 * 0.52 + n2 * 0.34 + n3 * 0.14;

        vec3 deepCol    = vec3(0.08, 0.56, 0.70);
        vec3 shallowCol = vec3(0.26, 0.84, 0.87);
        vec3 skyCol     = vec3(0.42, 0.76, 0.96);

        vec3 base = mix(deepCol, shallowCol, smoothstep(0.24, 0.78, wave));
        vec3 viewDir = normalize(cameraPosition - vWorldPos);
        float fresnel = pow(1.0 - max(viewDir.y, 0.0), 3.0);
        vec3 col = mix(base, skyCol, fresnel * 0.40);

        float ribbon = smoothstep(0.67, 0.80, n2 * 0.65 + n3 * 0.35);
        col = mix(col, vec3(0.94, 0.99, 1.0), ribbon * 0.30);

        vec3 nrm = normalize(vec3((n2 - 0.5) * 0.22, 1.0, (n3 - 0.5) * 0.22));
        vec3 halfVec = normalize(normalize(uSunDir) + viewDir);
        float spec = pow(max(dot(nrm, halfVec), 0.0), 64.0);
        col += vec3(1.0, 0.98, 0.90) * spec * 0.65;

        gl_FragColor = vec4(col, 0.92);
      }
    `,
  })
);
waterMesh.rotation.x = -Math.PI / 2;
waterMesh.position.y = WATER_Y;
scene.add(waterMesh);

// ============================================================================
// 3. Winding Japanese Countryside Closed Railway Spline
// ============================================================================
const TRACK_POINTS = [
  new THREE.Vector3(-24, TRACK_Y_BASE,  52), // 0: Approach to Natsuyama Station
  new THREE.Vector3(  0, TRACK_Y_BASE,  54), // 1: Natsuyama Station!
  new THREE.Vector3( 28, TRACK_Y_BASE,  50), // 2: Brick retaining wall curve
  new THREE.Vector3( 52, TRACK_Y_BASE,  30), // 3: Hillside embankment bluff
  new THREE.Vector3( 55, TRACK_Y_BASE,   2), // 4: South stone viaduct abutment
  new THREE.Vector3( 44, TRACK_Y_BASE, -26), // 5: Center of curved stone viaduct over river!
  new THREE.Vector3( 20, TRACK_Y_BASE, -48), // 6: North stone viaduct abutment
  new THREE.Vector3(-14, TRACK_Y_BASE, -56), // 7: Torii Shrine & Kitsune Fox Overlook
  new THREE.Vector3(-48, TRACK_Y_BASE, -38), // 8: Sunlit cedar & maple grove
  new THREE.Vector3(-60, TRACK_Y_BASE,  -4), // 9: Rural railroad crossing & farmhouse
  new THREE.Vector3(-48, TRACK_Y_BASE,  32), // 10: Brick cutting curving home
];

const trackCurve = new THREE.CatmullRomCurve3(TRACK_POINTS, true, 'centripetal', 0.5);
const TRACK_LENGTH = trackCurve.getLength();

function getTrackFrame(t) {
  const tt = ((t % 1) + 1) % 1;
  const pos = trackCurve.getPointAt(tt);
  const tan = trackCurve.getTangentAt(tt).normalize();
  const up = new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3().crossVectors(tan, up).normalize();
  return { pos, tan, right, up, t: tt };
}

function findNearestT(target) {
  let bestT = 0;
  let bestD = 1e9;
  for (let i = 0; i < 800; i++) {
    const t = i / 800;
    const p = trackCurve.getPointAt(t);
    const d = p.distanceToSquared(target);
    if (d < bestD) { bestD = d; bestT = t; }
  }
  return bestT;
}

const T_STATION  = findNearestT(new THREE.Vector3(0, TRACK_Y_BASE, 54));
const T_BRIDGE_0 = findNearestT(new THREE.Vector3(55, TRACK_Y_BASE, 4));
const T_BRIDGE_1 = findNearestT(new THREE.Vector3(22, TRACK_Y_BASE, -46));
const T_SHRINE   = findNearestT(new THREE.Vector3(-16, TRACK_Y_BASE, -56));
const T_CROSSING = findNearestT(new THREE.Vector3(-60, TRACK_Y_BASE, -4));
const T_START    = ((T_STATION - 18 / TRACK_LENGTH) + 1) % 1;

function isOnBridge(t) {
  const tt = ((t % 1) + 1) % 1;
  return tt >= T_BRIDGE_0 && tt <= T_BRIDGE_1;
}

// Pre-sample 600 points along the spline for fast, exact terrain grading & ballast masking!
const SPLINE_SAMPLES = 600;
const splineTable = [];
for (let i = 0; i < SPLINE_SAMPLES; i++) {
  const t = i / SPLINE_SAMPLES;
  const fr = getTrackFrame(t);
  splineTable.push({ t, x: fr.pos.x, z: fr.pos.z, rx: fr.right.x, rz: fr.right.z, onBridge: isOnBridge(t) });
}

function queryClosestTrack(x, z) {
  let bestD2 = 1e12;
  let best = splineTable[0];
  for (let i = 0; i < SPLINE_SAMPLES; i++) {
    const s = splineTable[i];
    const dx = x - s.x;
    const dz = z - s.z;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestD2) { bestD2 = d2; best = s; }
  }
  const dx = x - best.x;
  const dz = z - best.z;
  const signedLateral = dx * best.rx + dz * best.rz; // >0 = right/outer side, <0 = left/inner side
  return { dist: Math.sqrt(bestD2), signedLateral, sample: best };
}

function smoothstep(e0, e1, x) {
  const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

function distToPolyline(x, z, pts) {
  let best = 1e9;
  for (let i = 0; i < pts.length - 1; i++) {
    const ax = pts[i][0], az = pts[i][1];
    const bx = pts[i + 1][0], bz = pts[i + 1][1];
    const abx = bx - ax, abz = bz - az;
    const len2 = abx * abx + abz * abz;
    const u = Math.max(0, Math.min(1, ((x - ax) * abx + (z - az) * abz) / len2));
    const px = ax + abx * u, pz = az + abz * u;
    const d = Math.hypot(x - px, z - pz);
    if (d < best) best = d;
  }
  return best;
}

// Graceful meandering mountain river polyline flowing cleanly under the curved Stone Viaduct Bridge!
const RIVER_PATH = [
  [-18, -185],
  [  6, -118],
  [ 24,  -62],
  [ 38,  -22], // Flows right beneath the center of the curved viaduct arches!
  [ 64,   -8],
  [112,  -16],
  [185,  -36],
];

// ============================================================================
// 4. Smooth 240x240 Spline-Graded Heightfield + Stochastic PBR Landscape Shader
//    (Uses Artisan eroded height16 for outer mountains + exact rail-spline
//     grading + Artisan .tex stylized_grass, rail_ballast & cliff_rock maps!)
// ============================================================================
let rawHeightData = null;
let rawHWidth = 0;
let rawHHeight = 0;
let gradedGrid = null; // Exact 241x241 post-graded height table for millimeter-accurate prop placement!

function loadRawHeightmap(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const c = document.createElement('canvas');
      c.width = img.width;
      c.height = img.height;
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const px = ctx.getImageData(0, 0, img.width, img.height).data;
      rawHWidth = img.width;
      rawHHeight = img.height;
      rawHeightData = new Float32Array(rawHWidth * rawHHeight);
      for (let i = 0; i < rawHWidth * rawHHeight; i++) rawHeightData[i] = px[i * 4] / 255.0;
      resolve();
    };
    img.onerror = reject;
    img.src = url;
  });
}

function sampleArtisanBaseHeight(x, z) {
  if (!rawHeightData) return TRACK_Y_BASE - 0.5;
  const u = (x / TERRAIN_W + 0.5) * (rawHWidth - 1);
  const v = (z / TERRAIN_D + 0.5) * (rawHHeight - 1);
  const x0 = Math.max(0, Math.min(rawHWidth - 2, Math.floor(u)));
  const z0 = Math.max(0, Math.min(rawHHeight - 2, Math.floor(v)));
  const fx = Math.max(0, Math.min(1, u - x0));
  const fz = Math.max(0, Math.min(1, v - z0));
  const h00 = rawHeightData[z0 * rawHWidth + x0];
  const h10 = rawHeightData[z0 * rawHWidth + x0 + 1];
  const h01 = rawHeightData[(z0 + 1) * rawHWidth + x0];
  const h11 = rawHeightData[(z0 + 1) * rawHWidth + x0 + 1];
  const h = (h00 * (1 - fx) + h10 * fx) * (1 - fz) + (h01 * (1 - fx) + h11 * fx) * fz;
  return h * TERRAIN_H;
}

// Compute exact graded terrain elevation & material masks at any world (x, z)!
function evaluateLandscape(x, z) {
  // 1. Start from Artisan's 65k-drop eroded valley & surrounding Japanese mountain rim
  let y = sampleArtisanBaseHeight(x, z);

  // Keep inner meadow softly undulating above the river level before carving our exact river & track
  const rCenter = Math.hypot(x, z);
  const meadowBase = 13.7 + Math.sin(x * 0.032) * 0.55 + Math.cos(z * 0.028) * 0.55;
  const innerBlend = 1.0 - smoothstep(68, 128, rCenter);
  y = y * (1.0 - innerBlend * 0.72) + meadowBase * (innerBlend * 0.72);

  // 2. Sculpt lush grassy hillside embankments right behind our Red Brick Retaining Walls!
  const q = queryClosestTrack(x, z);
  const t = q.sample.t;

  const isBrickStretch1 = (t >= T_START - 0.04 && t <= T_BRIDGE_0 - 0.02);
  const isBrickStretch2 = (t >= T_CROSSING + 0.05 && t <= T_START - 0.05);
  if (isBrickStretch1 || isBrickStretch2) {
    // Rise gently from +2.3m right behind the brick wall (lateral +3.2..+20m) so the wall genuinely holds back a hill!
    const bankRise = smoothstep(2.4, 5.2, q.signedLateral) * (1.0 - smoothstep(14.0, 32.0, q.signedLateral));
    const endTaper = isBrickStretch1
      ? smoothstep(T_START - 0.04, T_START - 0.01, t) * (1.0 - smoothstep(T_BRIDGE_0 - 0.05, T_BRIDGE_0 - 0.015, t))
      : smoothstep(T_CROSSING + 0.05, T_CROSSING + 0.08, t) * (1.0 - smoothstep(T_START - 0.08, T_START - 0.05, t));
    y += bankRise * endTaper * 2.45;
  }

  // Gentle scenic knoll rising cleanly behind the Hillside Torii Shrine!
  const dShrineKnoll = Math.hypot(x - (-18), z - (-74));
  y += (1.0 - smoothstep(4, 24, dShrineKnoll)) * 3.4;

  // 3. Carve our graceful meandering river gorge cleanly down to Y=2.4m (submerged under WATER_Y=7.4m!)
  const dRiver = distToPolyline(x, z, RIVER_PATH);
  const riverHalfW = 16.5;
  const riverCarve = 1.0 - smoothstep(riverHalfW * 0.58, riverHalfW * 1.65, dRiver);
  const riverFloorY = 2.4 + smoothstep(0, riverHalfW * 0.7, dRiver) * 1.8;
  y = y * (1.0 - riverCarve) + riverFloorY * riverCarve;

  // 4. Exact Railway Spline Grading on LAND sections (smooth ramp down right at BOTH bridge abutments!)
  let ballastMask = 0.0;
  // Compute smooth bridge proximity factor: 0 on land, 1 on bridge, smooth 6m ramp right at bridge ends!
  const sCur = t * TRACK_LENGTH;
  const sB0  = T_BRIDGE_0 * TRACK_LENGTH;
  const sB1  = T_BRIDGE_1 * TRACK_LENGTH;
  const onBridgeRamp = smoothstep(sB0 - 4.5, sB0 + 3.0, sCur) * (1.0 - smoothstep(sB1 - 3.0, sB1 + 4.5, sCur));

  const landTrackWeight = (1.0 - onBridgeRamp) * (1.0 - smoothstep(2.0, 9.5, q.dist));
  if (landTrackWeight > 0.001) {
    // Track sits flush on natural earth at TRACK_Y_BASE - 0.14m!
    // Keep right side behind brick retaining walls raised so the hill stays behind the wall!
    const brickProtect = (isBrickStretch1 || isBrickStretch2) ? smoothstep(2.2, 3.6, q.signedLateral) : 0.0;
    const effW = landTrackWeight * (1.0 - brickProtect);
    const targetTrackGround = TRACK_Y_BASE - 0.14;
    y = y * (1.0 - effW) + targetTrackGround * effW;
  }

  // Rail-spline ballast mask (only on land sections, fades cleanly at bridge ends!)
  if (onBridgeRamp < 0.99) {
    ballastMask = (1.0 - onBridgeRamp) * (1.0 - smoothstep(1.35, 2.75, q.dist));
  }

  // Country dirt lane at the Railroad Crossing
  const crossFrame = getTrackFrame(T_CROSSING);
  const dxC = x - crossFrame.pos.x;
  const dzC = z - crossFrame.pos.z;
  const alongC = Math.abs(dxC * crossFrame.tan.x + dzC * crossFrame.tan.z);
  const acrossC = Math.abs(dxC * crossFrame.right.x + dzC * crossFrame.right.z);
  const roadMask = (1.0 - smoothstep(1.4, 2.5, alongC)) * (1.0 - smoothstep(22, 32, acrossC));

  // Riverbank sandy gravel collar right around waterline
  const sandMask = (1.0 - smoothstep(WATER_Y - 1.0, WATER_Y + 1.35, y)) * (1.0 - ballastMask);

  return { y, ballastMask, sandMask, roadMask };
}

function getTerrainHeight(x, z) {
  if (!gradedGrid) return TRACK_Y_BASE - 0.14;
  const gx = (x / TERRAIN_W + 0.5) * TERRAIN_SEGS;
  const gz = (z / TERRAIN_D + 0.5) * TERRAIN_SEGS;
  const x0 = Math.max(0, Math.min(TERRAIN_SEGS - 1, Math.floor(gx)));
  const z0 = Math.max(0, Math.min(TERRAIN_SEGS - 1, Math.floor(gz)));
  const fx = Math.max(0, Math.min(1, gx - x0));
  const fz = Math.max(0, Math.min(1, gz - z0));
  const stride = TERRAIN_SEGS + 1;
  const h00 = gradedGrid[z0 * stride + x0];
  const h10 = gradedGrid[z0 * stride + x0 + 1];
  const h01 = gradedGrid[(z0 + 1) * stride + x0];
  const h11 = gradedGrid[(z0 + 1) * stride + x0 + 1];
  return (h00 * (1 - fx) + h10 * fx) * (1 - fz) + (h01 * (1 - fx) + h11 * fx) * fz;
}

function getTerrainSlope(x, z) {
  const d = 1.6;
  const hx = (getTerrainHeight(x + d, z) - getTerrainHeight(x - d, z)) / (2 * d);
  const hz = (getTerrainHeight(x, z + d) - getTerrainHeight(x, z - d)) / (2 * d);
  return Math.hypot(hx, hz);
}

let terrainGeoRef = null;
let terrainMasksRef = null;

function buildStochasticLandscape(textures) {
  const geo = new THREE.PlaneGeometry(TERRAIN_W, TERRAIN_D, TERRAIN_SEGS, TERRAIN_SEGS);
  geo.rotateX(-Math.PI / 2);

  const posAttr = geo.attributes.position;
  const count = posAttr.count;
  const maskArr = new Float32Array(count * 3); // x=ballast, y=sand, z=road
  gradedGrid = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    const ev = evaluateLandscape(x, z);
    posAttr.setY(i, ev.y);
    gradedGrid[i] = ev.y;
    maskArr[i * 3]     = ev.ballastMask;
    maskArr[i * 3 + 1] = ev.sandMask;
    maskArr[i * 3 + 2] = ev.roadMask;
  }

  geo.setAttribute('aMasks', new THREE.BufferAttribute(maskArr, 3));
  geo.computeVertexNormals();
  terrainGeoRef = geo;
  terrainMasksRef = maskArr;

  // Configure seamless Artisan PBR textures for mipmapped stochastic sampling
  for (const t of Object.values(textures)) {
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  }

  const mat = new THREE.MeshStandardMaterial({
    roughness: 0.90,
    metalness: 0.0,
  });

  // Inject Stochastic Anti-Tiling + Slope-Based Cliff Rock + Rail-Spline Ballast + Rolling Wind-Wave Sheen Shader!
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uGrassMap    = { value: textures.grassBase };
    shader.uniforms.uGrassNrm    = { value: textures.grassNrm };
    shader.uniforms.uBallastMap  = { value: textures.ballastBase };
    shader.uniforms.uBallastNrm  = { value: textures.ballastNrm };
    shader.uniforms.uRockMap     = { value: textures.rockBase };
    shader.uniforms.uRockNrm     = { value: textures.rockNrm };
    shader.uniforms.uTime        = windUniforms.uTime;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec3 aMasks;
        varying vec3 vWorldPos;
        varying vec3 vWorldNrm;
        varying vec3 vMasks;`
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        vWorldNrm = normalize(mat3(modelMatrix) * objectNormal);
        vMasks = aMasks;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uGrassMap;
        uniform sampler2D uGrassNrm;
        uniform sampler2D uBallastMap;
        uniform sampler2D uBallastNrm;
        uniform sampler2D uRockMap;
        uniform sampler2D uRockNrm;
        uniform float uTime;
        varying vec3 vWorldPos;
        varying vec3 vWorldNrm;
        varying vec3 vMasks;

        vec4 hash4(vec2 p) {
          return fract(sin(vec4(
            1.0 + dot(p, vec2(37.0, 17.0)),
            2.0 + dot(p, vec2(11.0, 47.0)),
            3.0 + dot(p, vec2(41.0, 29.0)),
            4.0 + dot(p, vec2(23.0, 31.0))
          )) * 103.0);
        }

        // Smooth Inigo-Quilez-style 4-tap Voronoi Stochastic Tiling Mitigation!
        // Breaks up visible grid repetition across the entire 360x360m landscape with crisp textureGrad mipmaps!
        vec4 sampleStochastic(sampler2D samp, vec2 uv) {
          vec2 i = floor(uv);
          vec2 f = fract(uv);
          vec2 ddx = dFdx(uv);
          vec2 ddy = dFdy(uv);

          vec4 va = vec4(0.0);
          float w1 = 0.0;
          float w2 = 0.0;
          for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
              vec2 g = vec2(float(x), float(y));
              vec4 o = hash4(i + g);
              vec2 r = g - f + o.xy;
              float d = dot(r, r);
              float w = exp(-5.2 * d);
              // Per-cell random 90/180/270-ish rotation & offset eliminates tiling artifacts!
              float ang = o.z * 6.2831853;
              float ca = cos(ang), sa = sin(ang);
              mat2 rm = mat2(ca, -sa, sa, ca);
              vec2 ruv = rm * uv + o.zw;
              vec2 rddx = rm * ddx;
              vec2 rddy = rm * ddy;
              vec4 c = textureGrad(samp, ruv, rddx, rddy);
              va += w * c;
              w1 += w;
              w2 += w * w;
            }
          }
          return va / max(w1, 0.0001);
        }

        // Simple world-space organic macro noise for Ghibli sunlit meadow patches & noisy blend edges
        float macroNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          float a = fract(sin(dot(i, vec2(127.1, 311.7))) * 43758.5453);
          float b = fract(sin(dot(i + vec2(1.0, 0.0), vec2(127.1, 311.7))) * 43758.5453);
          float c = fract(sin(dot(i + vec2(0.0, 1.0), vec2(127.1, 311.7))) * 43758.5453);
          float d = fract(sin(dot(i + vec2(1.0, 1.0), vec2(127.1, 311.7))) * 43758.5453);
          return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
        }`
      )
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
        vec2 wXZ = vWorldPos.xz;
        float mNoise = macroNoise(wXZ * 0.045) * 0.65 + macroNoise(wXZ * 0.14) * 0.35;
        float edgeBreak = (macroNoise(wXZ * 0.55) - 0.5) * 0.36;

        // 1. Stochastic Stylized Ghibli Meadow Grass + Macro Sunlit Hue + World-Space Wind-Wave Sheen!
        vec3 grassCol = sampleStochastic(uGrassMap, wXZ * 0.14).rgb;
        // Lush painterly golden-lime sun patches vs cool emerald hill shades!
        vec3 meadowTint = mix(vec3(0.84, 0.96, 0.78), vec3(1.12, 1.09, 0.86), mNoise);
        grassCol *= meadowTint;
        // Panning world-space wind gust noise synced 1:1 with the 3D GPU grass blades!
        vec2 windDir = vec2(0.82, 0.57);
        float wGust = macroNoise(wXZ * 0.042 - windDir * uTime * 0.95) * 0.68
                    + macroNoise(wXZ * 0.095 - windDir * uTime * 1.65 + vec2(3.1, 1.7)) * 0.32;
        float windSheen = smoothstep(0.32, 0.88, wGust);
        grassCol = mix(grassCol, grassCol * vec3(1.18, 1.19, 0.88), windSheen * 0.42);
        // Distant high mountain ridges shift subtly cooler forest-emerald like Ghibli backgrounds
        float hillTint = smoothstep(20.0, 40.0, vWorldPos.y);
        grassCol = mix(grassCol, grassCol * vec3(0.76, 0.92, 0.84), hillTint * 0.65);

        // 2. Stochastic Crushed Gravel Railway Ballast (crisp crushed stone scale following rail spline!)
        vec3 ballastCol = sampleStochastic(uBallastMap, wXZ * 0.88).rgb;
        float ballastW = smoothstep(0.18, 0.72, vMasks.x + edgeBreak * 0.65);

        // 3. True Triplanar Slope-Based Cliff Rock (zero UV stretching or diagonal seams on steep gorge walls!)
        vec3 nAbs = abs(normalize(vWorldNrm));
        float slope = 1.0 - clamp(vWorldNrm.y, 0.0, 1.0);
        float cliffW = smoothstep(0.15, 0.36, slope + edgeBreak * 0.18);
        vec3 rockCol = vec3(0.45);
        if (cliffW > 0.005) {
          vec3 triW = pow(nAbs, vec3(4.0));
          triW /= max(triW.x + triW.y + triW.z, 0.0001);
          vec3 rX = sampleStochastic(uRockMap, vWorldPos.zy * 0.14).rgb;
          vec3 rY = sampleStochastic(uRockMap, vWorldPos.xz * 0.14).rgb;
          vec3 rZ = sampleStochastic(uRockMap, vWorldPos.xy * 0.14).rgb;
          rockCol = rX * triW.x + rY * triW.y + rZ * triW.z;
        }

        // 4. Warm Riverbank Sand / Pebble Shore & Crossing Dirt Country Lane
        vec3 sandCol = mix(vec3(0.82, 0.75, 0.56), ballastCol * vec3(1.12, 1.05, 0.88), 0.52);
        vec3 roadCol = mix(vec3(0.76, 0.62, 0.44), ballastCol * vec3(1.06, 0.95, 0.76), 0.35);

        vec3 surfCol = mix(grassCol, sandCol, smoothstep(0.25, 0.82, vMasks.y + edgeBreak * 0.35));
        surfCol = mix(surfCol, roadCol, smoothstep(0.20, 0.72, vMasks.z + edgeBreak * 0.40));
        surfCol = mix(surfCol, rockCol, cliffW);
        surfCol = mix(surfCol, ballastCol, ballastW);

        diffuseColor.rgb *= surfCol;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        // Blend stochastic tangent-space normal maps (with true triplanar normals on steep cliffs!)
        vec2 nXZ = vWorldPos.xz;
        float nEdge = (macroNoise(nXZ * 0.55) - 0.5) * 0.36;
        vec3 nWorldAbs = abs(normalize(vWorldNrm));
        float nSlope = 1.0 - clamp(vWorldNrm.y, 0.0, 1.0);
        float nCliffW = smoothstep(0.15, 0.36, nSlope + nEdge * 0.18);
        float nBallastW = smoothstep(0.18, 0.72, vMasks.x + nEdge * 0.65);

        vec3 nGrass   = sampleStochastic(uGrassNrm,   nXZ * 0.14).xyz * 2.0 - 1.0;
        vec3 nBallast = sampleStochastic(uBallastNrm, nXZ * 0.88).xyz * 2.0 - 1.0;
        vec3 nRock = vec3(0.0, 0.0, 1.0);
        if (nCliffW > 0.005) {
          vec3 nTriW = pow(nWorldAbs, vec3(4.0));
          nTriW /= max(nTriW.x + nTriW.y + nTriW.z, 0.0001);
          vec3 nrX = sampleStochastic(uRockNrm, vWorldPos.zy * 0.14).xyz * 2.0 - 1.0;
          vec3 nrY = sampleStochastic(uRockNrm, vWorldPos.xz * 0.14).xyz * 2.0 - 1.0;
          vec3 nrZ = sampleStochastic(uRockNrm, vWorldPos.xy * 0.14).xyz * 2.0 - 1.0;
          nRock = nrX * nTriW.x + nrY * nTriW.y + nrZ * nTriW.z;
        }

        vec3 nMix = mix(nGrass * 0.45, nRock * 0.92, nCliffW);
        nMix = mix(nMix, nBallast * 0.90, nBallastW);
        normal = normalize(normal + vec3(nMix.x * 0.42, 0.0, nMix.y * 0.42));`
      );
  };

  const terrainMesh = new THREE.Mesh(geo, mat);
  terrainMesh.receiveShadow = true;
  terrainMesh.castShadow = false;
  scene.add(terrainMesh);
  return terrainMesh;
}

// ============================================================================
// 5. Mathematical Spline-Conforming Mesh Bender (with automatic Z-subdivision!)
//    Subdivides long parapet/coping/wall triangles along Z so every stone arch
//    and brick retaining wall curves like liquid butter with ZERO kinks or gaps!
// ============================================================================
// Watertight Z-plane slicer: dices long straight Z triangles (parapets, coping slabs, cornices,
// brick walls) against uniform cross-section Z planes so every bent curve has ZERO T-junctions,
// ZERO diagonal sliver cracks, and silky-smooth coping tops!
function subdivideGeometryAlongZ(srcGeo, stepZ = 1.0) {
  const geo = srcGeo.index ? srcGeo.toNonIndexed() : srcGeo.clone();
  const posAttr = geo.attributes.position;
  const nrmAttr = geo.attributes.normal;
  const uvAttr  = geo.attributes.uv;
  const colAttr = geo.attributes.color;
  const tanAttr = geo.attributes.tangent;

  let zMin = Infinity, zMax = -Infinity;
  for (let i = 0; i < posAttr.count; i++) {
    const z = posAttr.getZ(i);
    if (z < zMin) zMin = z;
    if (z > zMax) zMax = z;
  }
  if (zMax - zMin <= stepZ + 1e-3) return geo;

  const planes = [];
  for (let z = Math.ceil((zMin + 1e-4) / stepZ) * stepZ; z < zMax - 1e-4; z += stepZ) {
    planes.push(z);
  }
  if (!planes.length) return geo;

  const outPos = [], outNrm = [], outUv = [], outCol = [], outTan = [];

  const readV = (idx) => ({
    p: [posAttr.getX(idx), posAttr.getY(idx), posAttr.getZ(idx)],
    n: nrmAttr ? [nrmAttr.getX(idx), nrmAttr.getY(idx), nrmAttr.getZ(idx)] : [0, 1, 0],
    u: uvAttr  ? [uvAttr.getX(idx), uvAttr.getY(idx)] : [0, 0],
    c: colAttr ? [colAttr.getX(idx), colAttr.getY(idx), colAttr.getZ(idx), colAttr.itemSize === 4 ? colAttr.getW(idx) : 1] : null,
    t: tanAttr ? [tanAttr.getX(idx), tanAttr.getY(idx), tanAttr.getZ(idx), tanAttr.getW(idx)] : null,
  });

  // Canonicalized edge-plane intersection (always interpolates low-Z -> high-Z so adjacent
  // triangles sharing an edge generate bit-for-bit identical split vertices = 100% watertight!)
  const intersectZ = (a, b, zPlane) => {
    const low = a.p[2] <= b.p[2] ? a : b;
    const high = a.p[2] <= b.p[2] ? b : a;
    const dz = high.p[2] - low.p[2];
    const t = Math.abs(dz) > 1e-7 ? (zPlane - low.p[2]) / dz : 0.5;
    const s = 1 - t;
    const nx = low.n[0] * s + high.n[0] * t;
    const ny = low.n[1] * s + high.n[1] * t;
    const nz = low.n[2] * s + high.n[2] * t;
    const nl = Math.hypot(nx, ny, nz) || 1;
    return {
      p: [low.p[0] * s + high.p[0] * t, low.p[1] * s + high.p[1] * t, zPlane],
      n: [nx / nl, ny / nl, nz / nl],
      u: [low.u[0] * s + high.u[0] * t, low.u[1] * s + high.u[1] * t],
      c: low.c ? [
        low.c[0] * s + high.c[0] * t,
        low.c[1] * s + high.c[1] * t,
        low.c[2] * s + high.c[2] * t,
        low.c[3] * s + high.c[3] * t,
      ] : null,
      t: low.t ? [
        low.t[0] * s + high.t[0] * t,
        low.t[1] * s + high.t[1] * t,
        low.t[2] * s + high.t[2] * t,
        low.t[3],
      ] : null,
    };
  };

  const clipPoly = (poly, zPlane, keepBelow) => {
    const res = [];
    const n = poly.length;
    for (let i = 0; i < n; i++) {
      const cur = poly[i];
      const nxt = poly[(i + 1) % n];
      const dCur = keepBelow ? (zPlane - cur.p[2]) : (cur.p[2] - zPlane);
      const dNxt = keepBelow ? (zPlane - nxt.p[2]) : (nxt.p[2] - zPlane);
      const inCur = dCur >= -1e-6;
      const inNxt = dNxt >= -1e-6;
      if (inCur) res.push(cur);
      if ((inCur && !inNxt) || (!inCur && inNxt)) {
        res.push(intersectZ(cur, nxt, zPlane));
      }
    }
    return res;
  };

  const pushTri = (a, b, c) => {
    for (const v of [a, b, c]) {
      outPos.push(v.p[0], v.p[1], v.p[2]);
      if (nrmAttr) outNrm.push(v.n[0], v.n[1], v.n[2]);
      if (uvAttr)  outUv.push(v.u[0], v.u[1]);
      if (colAttr) {
        if (colAttr.itemSize === 4) outCol.push(v.c[0], v.c[1], v.c[2], v.c[3]);
        else outCol.push(v.c[0], v.c[1], v.c[2]);
      }
      if (tanAttr) outTan.push(v.t[0], v.t[1], v.t[2], v.t[3]);
    }
  };

  for (let i = 0; i < posAttr.count; i += 3) {
    const v0 = readV(i), v1 = readV(i + 1), v2 = readV(i + 2);
    const tMinZ = Math.min(v0.p[2], v1.p[2], v2.p[2]);
    const tMaxZ = Math.max(v0.p[2], v1.p[2], v2.p[2]);

    let polys = [[v0, v1, v2]];
    for (let pIdx = 0; pIdx < planes.length; pIdx++) {
      const zp = planes[pIdx];
      if (zp <= tMinZ + 1e-5 || zp >= tMaxZ - 1e-5) continue;
      const nextPolys = [];
      for (const poly of polys) {
        const below = clipPoly(poly, zp, true);
        const above = clipPoly(poly, zp, false);
        if (below.length >= 3) nextPolys.push(below);
        if (above.length >= 3) nextPolys.push(above);
      }
      polys = nextPolys;
    }

    for (const poly of polys) {
      for (let k = 1; k + 1 < poly.length; k++) {
        pushTri(poly[0], poly[k], poly[k + 1]);
      }
    }
  }

  const res = new THREE.BufferGeometry();
  res.setAttribute('position', new THREE.Float32BufferAttribute(outPos, 3));
  if (nrmAttr) res.setAttribute('normal', new THREE.Float32BufferAttribute(outNrm, 3));
  if (uvAttr)  res.setAttribute('uv', new THREE.Float32BufferAttribute(outUv, 2));
  if (colAttr) res.setAttribute('color', new THREE.Float32BufferAttribute(outCol, colAttr.itemSize));
  if (tanAttr) res.setAttribute('tangent', new THREE.Float32BufferAttribute(outTan, 4));
  return res;
}

function conformObjectToSpline(root, sCenter, lateralOffset = 0, yOffset = 0, flipAlong = false, zScale = 1.0) {
  root.updateMatrixWorld(true);
  const vPos = new THREE.Vector3();
  const vNrm = new THREE.Vector3();
  const vTan = new THREE.Vector3();

  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry) return;
    // Slice cleanly at uniform 1.0m Z planes so curved parapets, coping & brick walls stay 100% watertight!
    const geo = subdivideGeometryAlongZ(obj.geometry, 1.0);
    obj.geometry = geo;

    if (!obj.matrix.equals(new THREE.Matrix4())) {
      geo.applyMatrix4(obj.matrix);
      obj.position.set(0, 0, 0);
      obj.rotation.set(0, 0, 0);
      obj.scale.set(1, 1, 1);
      obj.updateMatrix();
    }

    const pos = geo.attributes.position;
    const nrm = geo.attributes.normal;
    const tang = geo.attributes.tangent;

    for (let i = 0; i < pos.count; i++) {
      vPos.fromBufferAttribute(pos, i);
      const localX = flipAlong ? -vPos.x : vPos.x;
      const localY = vPos.y;
      const localZ = (flipAlong ? -vPos.z : vPos.z) * zScale;

      const s = sCenter + localZ;
      const frame = getTrackFrame(s / TRACK_LENGTH);
      // Strictly right-handed basis [left, up, tan] where left = -frame.right (det = +1!)
      // Prevents inverted normals, flipped winding & broken normal-map lighting on curves!
      const lx = -frame.right.x;
      const lz = -frame.right.z;

      pos.setXYZ(
        i,
        frame.pos.x + frame.right.x * lateralOffset + lx * localX,
        frame.pos.y + yOffset + localY,
        frame.pos.z + frame.right.z * lateralOffset + lz * localX
      );

      if (nrm) {
        vNrm.fromBufferAttribute(nrm, i);
        const nx = flipAlong ? -vNrm.x : vNrm.x;
        const ny = vNrm.y;
        const nz = flipAlong ? -vNrm.z : vNrm.z;
        const wx = lx * nx + frame.tan.x * nz;
        const wy = ny;
        const wz = lz * nx + frame.tan.z * nz;
        const l = Math.hypot(wx, wy, wz) || 1;
        nrm.setXYZ(i, wx / l, wy / l, wz / l);
      }

      if (tang) {
        vTan.fromBufferAttribute(tang, i);
        const wSign = tang.getW(i);
        const tx = flipAlong ? -vTan.x : vTan.x;
        const ty = vTan.y;
        const tz = flipAlong ? -vTan.z : vTan.z;
        const wx = lx * tx + frame.tan.x * tz;
        const wy = ty;
        const wz = lz * tx + frame.tan.z * tz;
        const l = Math.hypot(wx, wy, wz) || 1;
        tang.setXYZW(i, wx / l, wy / l, wz / l, wSign);
      }
    }

    pos.needsUpdate = true;
    if (nrm) nrm.needsUpdate = true;
    if (tang) tang.needsUpdate = true;
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
  });

  root.position.set(0, 0, 0);
  root.rotation.set(0, 0, 0);
  root.scale.set(1, 1, 1);
}

// ============================================================================
// 6. Procedural Audio Engine (Solo Ghibli Piano + Ambience + Spatial River/Crossing)
// ============================================================================
class CountrysideAudio {
  constructor() {
    this.ctx = null;
    this.buffers = new Map();
    this.started = false;
    this.vol = { music: 0.44, ambience: 0.65, sfx: 0.80 };
    this.gains = {};
    this.riverGain = null;
    this.crossingGain = null;
    this.activeBellGain = null;
  }

  async loadAll(files, onProgress) {
    const entries = Object.entries(files);
    for (let i = 0; i < entries.length; i++) {
      const [key, url] = entries[i];
      try {
        const res = await fetch(url);
        const arr = await res.arrayBuffer();
        this.buffers.set(key, arr);
      } catch (e) {
        console.warn('Audio fetch skipped:', key, e);
      }
      if (onProgress) onProgress(i + 1, entries.length);
    }
  }

  async start() {
    if (this.started) {
      if (this.ctx && this.ctx.state === 'suspended') await this.ctx.resume();
      return;
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AC();
    if (this.ctx.state === 'suspended') await this.ctx.resume();

    for (const [key, raw] of this.buffers.entries()) {
      if (raw instanceof ArrayBuffer) {
        try {
          const decoded = await this.ctx.decodeAudioData(raw.slice(0));
          this.buffers.set(key, decoded);
        } catch (e) {
          console.warn('Decode failed:', key, e);
        }
      }
    }

    const master = this.ctx.createGain();
    master.connect(this.ctx.destination);

    this.gains.music = this.ctx.createGain();
    this.gains.music.gain.value = this.vol.music * 0.48;
    this.gains.music.connect(master);

    this.gains.ambience = this.ctx.createGain();
    this.gains.ambience.gain.value = this.vol.ambience * 0.65;
    this.gains.ambience.connect(master);

    this.gains.sfx = this.ctx.createGain();
    this.gains.sfx.gain.value = this.vol.sfx * 0.85;
    this.gains.sfx.connect(master);

    this._loop('countryside_music', this.gains.music, 1.0);
    this._loop('summer_ambience', this.gains.ambience, 0.85);

    this.riverGain = this.ctx.createGain();
    this.riverGain.gain.value = 0.0;
    this.riverGain.connect(this.gains.ambience);
    this._loop('river_loop', this.riverGain, 1.0);

    this.crossingGain = this.ctx.createGain();
    this.crossingGain.gain.value = 0.0;
    this.crossingGain.connect(this.gains.sfx);
    this._loop('crossing_ding', this.crossingGain, 0.85);

    // 5 Spatialized 3D HRTF Japanese Summer Cicada Groves around the valley!
    // Each sunlit tree cluster sings out-of-phase at a slightly different pitch and pans naturally in 3D space!
    this.cicadaNodes = [];
    const cicadaSpots = [
      { pos: [ 28, 12,  60], rate: 1.00, offset: 0.0, gain: 0.42 }, // Sunlit brick-wall ridge grove
      { pos: [ 58, 13,  18], rate: 0.95, offset: 2.1, gain: 0.38 }, // East viaduct woods
      { pos: [-18, 14, -71], rate: 1.05, offset: 3.7, gain: 0.44 }, // Hillside torii maple grove
      { pos: [-76, 11,  14], rate: 0.93, offset: 1.3, gain: 0.40 }, // Crossing farmhouse grove
      { pos: [-10, 12,  42], rate: 1.04, offset: 4.5, gain: 0.34 }, // Natsuyama Station shady woods
    ];
    const cicadaBuf = this.buffers.get('cicadas_loop');
    if (cicadaBuf && cicadaBuf instanceof AudioBuffer) {
      for (const spot of cicadaSpots) {
        const src = this.ctx.createBufferSource();
        src.buffer = cicadaBuf;
        src.loop = true;
        src.playbackRate.value = spot.rate;

        const g = this.ctx.createGain();
        g.gain.value = spot.gain;

        const panner = this.ctx.createPanner();
        panner.panningModel = 'HRTF';
        panner.distanceModel = 'inverse';
        panner.refDistance = 12;
        panner.maxDistance = 75;
        panner.rolloffFactor = 1.65;
        panner.positionX.value = spot.pos[0];
        panner.positionY.value = spot.pos[1];
        panner.positionZ.value = spot.pos[2];

        src.connect(g);
        g.connect(panner);
        panner.connect(this.gains.ambience);
        src.start(0, spot.offset % cicadaBuf.duration);
        this.cicadaNodes.push({ src, g, panner });
      }
    }

    this.started = true;
  }

  _loop(key, dest, gainVal) {
    const buf = this.buffers.get(key);
    if (!buf || !(buf instanceof AudioBuffer)) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const g = this.ctx.createGain();
    g.gain.value = gainVal;
    src.connect(g);
    g.connect(dest);
    src.start();
  }

  playBell(volume = 0.92, rate = 1.0) {
    if (!this.started || !this.ctx) return;
    const buf = this.buffers.get('handcar_bell');
    if (!buf || !(buf instanceof AudioBuffer)) return;
    const now = this.ctx.currentTime;
    // Smoothly duck any still-ringing previous strike so holding Space loops cleanly with ZERO muddy layering!
    if (this.activeBellGain) {
      try {
        this.activeBellGain.gain.cancelScheduledValues(now);
        this.activeBellGain.gain.setValueAtTime(this.activeBellGain.gain.value, now);
        this.activeBellGain.gain.linearRampToValueAtTime(0.0001, now + 0.055);
      } catch (_) {}
    }
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rate;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(volume, now);
    src.connect(g);
    g.connect(this.gains.sfx);
    src.start(now);
    this.activeBellGain = g;
  }

  playOneShot(key, volume = 1.0, rate = 1.0) {
    if (!this.started || !this.ctx) return;
    const buf = this.buffers.get(key);
    if (!buf || !(buf instanceof AudioBuffer)) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rate;
    const g = this.ctx.createGain();
    g.gain.value = volume;
    src.connect(g);
    g.connect(this.gains.sfx);
    src.start();
  }

  playVar(prefix, count, volume = 1.0, rate = 1.0) {
    const idx = 1 + Math.floor(Math.random() * count);
    this.playOneShot(`${prefix}_0${idx}`, volume, rate);
  }

  setVolume(channel, val01) {
    this.vol[channel] = val01;
    if (!this.started) return;
    if (channel === 'music') this.gains.music.gain.setTargetAtTime(val01 * 0.48, this.ctx.currentTime, 0.08);
    if (channel === 'ambience') this.gains.ambience.gain.setTargetAtTime(val01 * 0.65, this.ctx.currentTime, 0.08);
    if (channel === 'sfx') this.gains.sfx.gain.setTargetAtTime(val01 * 0.85, this.ctx.currentTime, 0.08);
  }

  updateSpatial(riverProx, crossingProx, camPos, camFwd, camUp) {
    if (!this.started || !this.ctx) return;
    const now = this.ctx.currentTime;
    this.riverGain.gain.setTargetAtTime(riverProx * 0.95, now, 0.15);
    this.crossingGain.gain.setTargetAtTime(crossingProx * 0.72, now, 0.12);

    // Sync Web Audio 3D listener to live camera pose so cicada groves pan naturally in 3D space!
    if (camPos && camFwd && camUp && this.ctx.listener) {
      const L = this.ctx.listener;
      if (L.positionX) {
        L.positionX.setTargetAtTime(camPos.x, now, 0.05);
        L.positionY.setTargetAtTime(camPos.y, now, 0.05);
        L.positionZ.setTargetAtTime(camPos.z, now, 0.05);
        L.forwardX.setTargetAtTime(camFwd.x, now, 0.05);
        L.forwardY.setTargetAtTime(camFwd.y, now, 0.05);
        L.forwardZ.setTargetAtTime(camFwd.z, now, 0.05);
        L.upX.setTargetAtTime(camUp.x, now, 0.05);
        L.upY.setTargetAtTime(camUp.y, now, 0.05);
        L.upZ.setTargetAtTime(camUp.z, now, 0.05);
      } else if (L.setPosition) {
        L.setPosition(camPos.x, camPos.y, camPos.z);
        L.setOrientation(camFwd.x, camFwd.y, camFwd.z, camUp.x, camUp.y, camUp.z);
      }
    }
  }
}

const audio = new CountrysideAudio();

// ============================================================================
// 7. World Assembly: Rails, Curved Viaduct, Curved Brick Walls & Landmarks
// ============================================================================
const gltfLoader = new GLTFLoader();
const texLoader = new THREE.TextureLoader();
const models = new Map();
const socketDebugGroup = new THREE.Group();
socketDebugGroup.visible = false;
scene.add(socketDebugGroup);

const lodObjects = [];
const windUniforms = { uTime: { value: 0 } };
const meadowUniforms = {
  uCameraXZ: { value: new THREE.Vector2() },
  uGrassRange: { value: 1.0 },
};
let totalSocketCount = 0;

function registerSocketMarker(worldPos, label) {
  totalSocketCount++;
  const m = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.18, 0),
    new THREE.MeshBasicMaterial({ color: '#2dff98', wireframe: true })
  );
  m.position.copy(worldPos);
  m.userData.label = label;
  socketDebugGroup.add(m);
}

function enableShadows(root, cast = true, receive = true) {
  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = cast;
      obj.receiveShadow = receive;
    }
  });
}

function buildRailwayTracks() {
  const segs = 360;
  // Twin continuous gleaming steel rails at exact narrow gauge +-0.55m
  // (Ballast is now rendered directly on the smooth spline-graded landscape shader!)
  const railMat = new THREE.MeshStandardMaterial({ color: '#8f9aa8', metalness: 0.92, roughness: 0.26 });
  for (const side of [-1, 1]) {
    const pts = [];
    for (let i = 0; i < segs; i++) {
      const { pos, right } = getTrackFrame(i / segs);
      pts.push(new THREE.Vector3(pos.x + right.x * side * (GAUGE / 2), pos.y + 0.055, pos.z + right.z * side * (GAUGE / 2)));
    }
    const railCurve = new THREE.CatmullRomCurve3(pts, true);
    const railGeo = new THREE.TubeGeometry(railCurve, 480, 0.042, 6, true);
    const railMesh = new THREE.Mesh(railGeo, railMat);
    railMesh.castShadow = true;
    railMesh.receiveShadow = true;
    scene.add(railMesh);
  }

  // Subtle bridge gravel trough ONLY inside the stone viaduct parapets!
  const bSegs = 64;
  const bPos = [], bIdx = [];
  for (let i = 0; i <= bSegs; i++) {
    const t = T_BRIDGE_0 + (i / bSegs) * (T_BRIDGE_1 - T_BRIDGE_0);
    const { pos, right } = getTrackFrame(t);
    bPos.push(pos.x - right.x * 1.28, pos.y - 0.07, pos.z - right.z * 1.28);
    bPos.push(pos.x + right.x * 1.28, pos.y - 0.07, pos.z + right.z * 1.28);
    if (i < bSegs) {
      const a = i * 2, b = (i + 1) * 2;
      bIdx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  const bGeo = new THREE.BufferGeometry();
  bGeo.setAttribute('position', new THREE.Float32BufferAttribute(bPos, 3));
  bGeo.setIndex(bIdx);
  bGeo.computeVertexNormals();
  const bMesh = new THREE.Mesh(bGeo, new THREE.MeshStandardMaterial({ color: '#9c8b70', roughness: 0.94 }));
  bMesh.receiveShadow = true;
  scene.add(bMesh);

  // Instanced Artisan Wooden Sleepers (rail_sleeper.glb) every 0.78m!
  const sleeperScene = models.get('rail_sleeper').scene;
  const sleeperMeshes = [];
  sleeperScene.traverse((o) => { if (o.isMesh) sleeperMeshes.push(o); });
  const count = Math.floor(TRACK_LENGTH / 0.78);
  const dummy = new THREE.Object3D();
  for (const src of sleeperMeshes) {
    const inst = new THREE.InstancedMesh(src.geometry, src.material, count);
    inst.receiveShadow = true;
    inst.castShadow = false;
    for (let i = 0; i < count; i++) {
      const { pos, tan } = getTrackFrame(i / count);
      dummy.position.set(pos.x, pos.y - 0.075, pos.z);
      dummy.rotation.set(0, Math.atan2(tan.x, tan.z), 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    inst.instanceMatrix.needsUpdate = true;
    scene.add(inst);
  }
}

let handcarRoot = null;
let handcarNodes = {};
let automatonRoot = null;
let automatonMixer = null;
let automatonActions = {};
let automatonState = 'wave';
let automatonGreetCooldown = 0;
let stationPos = new THREE.Vector3();
let bridgeCenterPos = new THREE.Vector3();
let shrinePos = new THREE.Vector3();
let foxRoot = null;
let foxBodyNode = null;
let foxHeadNode = null;
let foxTailNode = null;
let foxBodyBaseY = 0.48;
let foxBaseY = 0;
let foxHopTimer = 0;
let crossingPos = new THREE.Vector3();
const crossingBarriers = [];
const crossingLights = [];

function buildLandmarksAndProps() {
  // --------------------------------------------------------------------------
  // A. Natsuyama Station ("なつやま") + Waving 16-Bone IK Clockwork Automaton!
  // --------------------------------------------------------------------------
  {
    const frame = getTrackFrame(T_STATION);
    const st = models.get('natsuyama_station').scene.clone();
    const offsetLeft = -3.35;
    st.position.set(
      frame.pos.x + frame.right.x * offsetLeft,
      frame.pos.y - 0.14,
      frame.pos.z + frame.right.z * offsetLeft
    );
    st.rotation.y = Math.atan2(frame.right.x, frame.right.z);
    enableShadows(st, true, true);
    scene.add(st);
    st.updateMatrixWorld(true);
    stationPos.copy(st.position);

    const lanternSock = st.getObjectByName('lantern_light');
    if (lanternSock) {
      const wp = new THREE.Vector3();
      lanternSock.getWorldPosition(wp);
      const pl = new THREE.PointLight('#ffbe5c', 1.8, 14, 1.5);
      pl.position.copy(wp);
      scene.add(pl);
      registerSocketMarker(wp, 'station.lantern_light');
    }

    const robotSock = st.getObjectByName('robot_spot');
    const autoGltf = models.get('clockwork_automaton');
    automatonRoot = autoGltf.scene;
    if (robotSock) {
      const wp = new THREE.Vector3();
      robotSock.getWorldPosition(wp);
      automatonRoot.position.copy(wp);
      registerSocketMarker(wp, 'station.robot_spot');
    } else {
      automatonRoot.position.copy(st.position).add(new THREE.Vector3(0, 0.95, 0));
    }
    automatonRoot.rotation.y = st.rotation.y;
    enableShadows(automatonRoot, true, true);
    scene.add(automatonRoot);

    automatonMixer = new THREE.AnimationMixer(automatonRoot);
    for (const clip of autoGltf.animations) {
      const act = automatonMixer.clipAction(clip);
      act.setLoop(THREE.LoopRepeat, Infinity);
      automatonActions[clip.name] = act;
    }
    if (automatonActions.wave) {
      automatonActions.wave.play();
      automatonActions.wave.timeScale = 0.78;
      automatonState = 'wave';
    }
  }

  // --------------------------------------------------------------------------
  // B. 100% SPLINE-CONFORMED CURVED MOSSY STONE VIADUCT BRIDGE + STATIC END ABUTMENTS!
  //    Right-handed spline bending (det=+1) + monumental flared stone end foundations!
  // --------------------------------------------------------------------------
  {
    const sStart = T_BRIDGE_0 * TRACK_LENGTH;
    const sEnd   = T_BRIDGE_1 * TRACK_LENGTH;
    const arcLen = sEnd - sStart;
    const numSpans = Math.max(5, Math.round(arcLen / 12.0));
    const spanStep = arcLen / numSpans;
    const zScale = spanStep / 12.0;
    bridgeCenterPos.copy(getTrackFrame((T_BRIDGE_0 + T_BRIDGE_1) * 0.5).pos);

    for (let i = 0; i < numSpans; i++) {
      const sCenter = sStart + (i + 0.5) * spanStep;
      const arch = models.get('stone_viaduct_arch').scene.clone();
      conformObjectToSpline(arch, sCenter, 0, -0.14, false, zScale * 1.004);
      enableShadows(arch, true, true);
      scene.add(arch);
    }

    // Monumental static mossy stone abutment piers & flared wing-walls anchoring BOTH bridge ends!
    const fStart = getTrackFrame(T_BRIDGE_0);
    const abutStart = models.get('bridge_abutment').scene.clone();
    abutStart.position.set(fStart.pos.x, fStart.pos.y - 0.14, fStart.pos.z);
    abutStart.rotation.y = Math.atan2(fStart.tan.x, fStart.tan.z);
    enableShadows(abutStart, true, true);
    scene.add(abutStart);

    const fEnd = getTrackFrame(T_BRIDGE_1);
    const abutEnd = models.get('bridge_abutment').scene.clone();
    abutEnd.position.set(fEnd.pos.x, fEnd.pos.y - 0.14, fEnd.pos.z);
    abutEnd.rotation.y = Math.atan2(-fEnd.tan.x, -fEnd.tan.z);
    enableShadows(abutEnd, true, true);
    scene.add(abutEnd);
  }

  // --------------------------------------------------------------------------
  // C. 100% SPLINE-CONFORMED CURVED RED BRICK RETAINING WALLS!
  //    Right-handed (det=+1) so brick normal maps & stone coping catch warm sunlight!
  // --------------------------------------------------------------------------
  const placeCurvedBrickWall = (tStart, tEnd, sideSign) => {
    let deltaT = tEnd - tStart;
    if (deltaT < 0) deltaT += 1;
    const arcLen = deltaT * TRACK_LENGTH;
    const count = Math.max(4, Math.round(arcLen / 6.0));
    const segStep = arcLen / count;
    const zScale = segStep / 6.0;

    for (let i = 0; i < count; i++) {
      const sCenter = tStart * TRACK_LENGTH + (i + 0.5) * segStep;
      const wall = models.get('brick_wall_seg').scene.clone();
      // flipAlong = (sideSign > 0) rotates clean -X brick face inward toward track while keeping det = +1!
      conformObjectToSpline(wall, sCenter, sideSign * 2.75, -0.28, sideSign > 0, zScale * 1.005);
      enableShadows(wall, true, true);
      scene.add(wall);
    }
  };

  placeCurvedBrickWall(T_START - 0.04, T_BRIDGE_0 - 0.014, +1);
  placeCurvedBrickWall(T_CROSSING + 0.05, T_START - 0.05, +1);

  // --------------------------------------------------------------------------
  // D. Countryside Telegraph Poles + Real Sagging Catenary Wires via Sockets!
  // --------------------------------------------------------------------------
  {
    const poleCount = 16;
    const wireAnchors = { wire_l: [], wire_r: [], wire_c: [] };
    for (let i = 0; i < poleCount; i++) {
      const t = (i / poleCount + 0.02) % 1;
      if (isOnBridge(t)) continue;
      const frame = getTrackFrame(t);
      const pole = models.get('telegraph_pole').scene.clone();
      const px = frame.pos.x + frame.right.x * 4.55;
      const pz = frame.pos.z + frame.right.z * 4.55;
      const py = getTerrainHeight(px, pz) - 0.10;
      pole.position.set(px, py, pz);
      pole.rotation.y = Math.atan2(frame.tan.x, frame.tan.z);
      enableShadows(pole, true, true);
      scene.add(pole);
      pole.updateMatrixWorld(true);

      for (const sName of ['wire_l', 'wire_r', 'wire_c']) {
        const sock = pole.getObjectByName(sName);
        if (sock) {
          const wp = new THREE.Vector3();
          sock.getWorldPosition(wp);
          wireAnchors[sName].push({ pos: wp, t });
          if (i % 3 === 0) registerSocketMarker(wp, `pole.${sName}`);
        }
      }
    }

    const wireMat = new THREE.LineBasicMaterial({ color: '#1f282e', transparent: true, opacity: 0.74 });
    for (const sName of ['wire_l', 'wire_r', 'wire_c']) {
      const list = wireAnchors[sName];
      for (let i = 0; i < list.length; i++) {
        const a = list[i];
        const b = list[(i + 1) % list.length];
        if (a.pos.distanceTo(b.pos) > 48) continue;
        const mid = a.pos.clone().lerp(b.pos, 0.5);
        mid.y -= 1.05;
        const curve = new THREE.QuadraticBezierCurve3(a.pos, mid, b.pos);
        scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(14)), wireMat));
      }
    }
  }

  // --------------------------------------------------------------------------
  // E. Hillside Vermilion Torii Shrine & Kitsune Red Fox Overlook!
  // --------------------------------------------------------------------------
  {
    const frame = getTrackFrame(T_SHRINE);
    const sx = frame.pos.x + frame.right.x * 12.5;
    const sz = frame.pos.z + frame.right.z * 12.5;
    const sy = getTerrainHeight(sx, sz) + 0.10;

    const shrine = models.get('torii_shrine').scene.clone();
    shrine.position.set(sx, sy, sz);
    shrine.rotation.y = Math.atan2(frame.pos.x - sx, frame.pos.z - sz);
    enableShadows(shrine, true, true);
    scene.add(shrine);
    shrine.updateMatrixWorld(true);
    shrinePos.copy(shrine.position);

    for (const ln of ['lantern_l', 'lantern_r']) {
      const sock = shrine.getObjectByName(ln);
      if (sock) {
        const wp = new THREE.Vector3();
        sock.getWorldPosition(wp);
        registerSocketMarker(wp, `torii.${ln}`);
      }
    }

    foxRoot = models.get('shrine_fox').scene.clone();
    const fx = frame.pos.x + frame.right.x * 6.5;
    const fz = frame.pos.z + frame.right.z * 6.5;
    foxBaseY = getTerrainHeight(fx, fz) - 0.10;
    foxRoot.position.set(fx, foxBaseY, fz);
    foxRoot.rotation.y = Math.atan2(frame.pos.x - fx, frame.pos.z - fz);
    foxRoot.scale.setScalar(1.22);
    enableShadows(foxRoot, true, true);
    scene.add(foxRoot);

    foxBodyNode = foxRoot.getObjectByName('fox_body');
    foxHeadNode = foxRoot.getObjectByName('fox_head');
    foxTailNode = foxRoot.getObjectByName('fox_tail');
    if (foxBodyNode) foxBodyBaseY = foxBodyNode.position.y;
  }

  // --------------------------------------------------------------------------
  // F. Classic Japanese Rural Railroad Crossing (Fumikiri)
  // --------------------------------------------------------------------------
  {
    const frame = getTrackFrame(T_CROSSING);
    crossingPos.copy(frame.pos);
    const deck = new THREE.Mesh(
      new THREE.BoxGeometry(3.8, 0.12, 4.4),
      new THREE.MeshStandardMaterial({ color: '#8a6845', roughness: 0.90 })
    );
    deck.position.set(frame.pos.x, frame.pos.y - 0.05, frame.pos.z);
    deck.rotation.y = Math.atan2(frame.tan.x, frame.tan.z);
    deck.receiveShadow = true;
    scene.add(deck);

    for (const side of [-1, 1]) {
      const post = models.get('rail_crossing').scene.clone();
      const offset = side * 2.65;
      // Place each crossing post on opposite corners of the dirt lane so barrier arms drop RIGHT ACROSS the road!
      const along = -side * 1.85;
      post.position.set(
        frame.pos.x + frame.right.x * offset + frame.tan.x * along,
        frame.pos.y - 0.14,
        frame.pos.z + frame.right.z * offset + frame.tan.z * along
      );
      // Local +Z faces outward along +-right (road traffic) & local +X barrier_arm swings cleanly across the dirt road!
      post.rotation.y = side > 0
        ? Math.atan2(frame.right.x, frame.right.z)
        : Math.atan2(-frame.right.x, -frame.right.z);
      enableShadows(post, true, true);
      scene.add(post);
      post.updateMatrixWorld(true);

      const arm = post.getObjectByName('barrier_arm');
      if (arm) {
        arm.rotation.z = 1.38;
        crossingBarriers.push(arm);
      }
      for (const ln of ['lamp_l', 'lamp_r']) {
        const sock = post.getObjectByName(ln);
        if (sock) {
          const wp = new THREE.Vector3();
          sock.getWorldPosition(wp);
          const pl = new THREE.PointLight('#ff2818', 0, 12, 1.7);
          pl.position.copy(wp);
          scene.add(pl);
          crossingLights.push({ light: pl, phase: ln === 'lamp_l' ? 0 : Math.PI });
          registerSocketMarker(wp, `crossing.${ln}`);
        }
      }
    }
  }

  // --------------------------------------------------------------------------
  // G. Cozy Countryside Farmhouses Nestled in the Sunlit Valley Meadows!
  // --------------------------------------------------------------------------
  const farmSpots = [
    { x: -74, z:  12, ry:  1.10 }, // Visible beside the Railroad Crossing lane!
    { x: -10, z:  16, ry:  0.55 }, // Warm valley cottage across the sunlit meadow
  ];
  for (let fi = 0; fi < farmSpots.length; fi++) {
    const fs = farmSpots[fi];
    const fy = getTerrainHeight(fs.x, fs.z) - 0.15;
    const house = models.get('farmhouse').scene.clone();
    house.position.set(fs.x, fy, fs.z);
    house.rotation.y = fs.ry;
    enableShadows(house, true, true);
    scene.add(house);
    house.updateMatrixWorld(true);
    const porchSock = house.getObjectByName('porch_light');
    if (porchSock) {
      const wp = new THREE.Vector3();
      porchSock.getWorldPosition(wp);
      registerSocketMarker(wp, `farmhouse${fi + 1}.porch_light`);
    }
  }

  // --------------------------------------------------------------------------
  // H. Hero Wooden & Iron Railway Handcar (Dressin)!
  // --------------------------------------------------------------------------
  {
    handcarRoot = models.get('handcar').scene;
    enableShadows(handcarRoot, true, true);
    scene.add(handcarRoot);
    handcarNodes = {
      pump: handcarRoot.getObjectByName('pump_lever'),
      pumpRod: handcarRoot.getObjectByName('pump_rod'),
      pumpCrank: handcarRoot.getObjectByName('pump_crank'),
      bell: handcarRoot.getObjectByName('brass_bell'),
      wheels: [
        handcarRoot.getObjectByName('wheel_fl'),
        handcarRoot.getObjectByName('wheel_fr'),
        handcarRoot.getObjectByName('wheel_rl'),
        handcarRoot.getObjectByName('wheel_rr'),
      ].filter(Boolean),
      camRider: handcarRoot.getObjectByName('cam_rider'),
      camChase: handcarRoot.getObjectByName('cam_chase'),
    };
  }
}

// ============================================================================
// 8. Studio Ghibli Spherical-Normal SVG Leaf-Card Trees, Cypresses & Shrubs!
//    Zero low-poly icospheres or cones: smooth Catmull-Rom Artisan trunks +
//    dense Artisan SVG alpha-cutout leaf bouquets with transferred radial normals,
//    warm backlit subsurface glow, dappled leaf shadows, and summer wind flutter!
// ============================================================================
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function applyWindSway(material, amp = 0.085) {
  const mat = material.clone();
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = windUniforms.uTime;
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vec4 instWorld = instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        float sway = sin(uTime * 2.2 + instWorld.x * 0.35 + instWorld.z * 0.28) * ${amp.toFixed(4)};
        float hMask = clamp(position.y * 2.1, 0.0, 1.0);
        transformed.x += sway * hMask * hMask;
        transformed.z += sway * 0.55 * hMask * hMask;`
      );
  };
  return mat;
}

// Build a merged spherical-normal leaf-card canopy BufferGeometry from lobe descriptors!
// Every card vertex receives a smooth radial normal pointing outward from its lobe center
// (the classic Blender->Three.js "Ghibli Normal Transfer" technique!) so hundreds of
// fluttering SVG leaf cutouts shade together as lush, billowy, hand-painted clouds!
function createGhibliCanopyGeometry(lobes, seed = 77) {
  const rand = mulberry32(seed);
  const positions = [];
  const normals = [];
  const uvs = [];
  const heights = [];
  const phases = [];
  const indices = [];

  // Compute vertical crown bounds & overall crown center for continuous shading
  let minY = 1e9, maxY = -1e9;
  const crownCenter = new THREE.Vector3();
  for (const lb of lobes) {
    crownCenter.add(lb.center);
    minY = Math.min(minY, lb.center.y - lb.ry);
    maxY = Math.max(maxY, lb.center.y + lb.ry);
  }
  crownCenter.divideScalar(lobes.length);

  const q = new THREE.Quaternion();
  const e = new THREE.Euler();
  const p = new THREE.Vector3();
  const nLobe = new THREE.Vector3();
  const nCrown = new THREE.Vector3();
  const cornerUV = [[0, 0], [1, 0], [1, 1], [0, 1]];
  let vBase = 0;

  for (const lb of lobes) {
    for (let c = 0; c < lb.cards; c++) {
      // Fibonacci-jittered point near lobe shell for full puffy silhouette without hollow gaps
      const u = (c + 0.5) / lb.cards;
      const phi = Math.acos(1 - 2 * u);
      const theta = Math.PI * (1 + Math.sqrt(5)) * c + (rand() - 0.5) * 0.6;
      const radFrac = lb.innerMin + rand() * (1.0 - lb.innerMin);
      const cx = lb.center.x + Math.sin(phi) * Math.cos(theta) * lb.rx * radFrac;
      const cy = lb.center.y + Math.cos(phi) * lb.ry * radFrac;
      const cz = lb.center.z + Math.sin(phi) * Math.sin(theta) * lb.rz * radFrac;

      const sz = lb.cardSize * (0.78 + rand() * 0.44);
      const hs = sz * 0.5;
      // Organic random card orientation (or upright-biased for feathery cypress sprays!)
      if (lb.upright) {
        e.set((rand() - 0.5) * 0.55, rand() * Math.PI * 2, (rand() - 0.5) * 0.35);
      } else {
        e.set((rand() - 0.5) * 2.2, rand() * Math.PI * 2, (rand() - 0.5) * 2.2);
      }
      q.setFromEuler(e);
      const cardPhase = rand() * Math.PI * 2;

      const corners = [
        [-hs, -hs, 0],
        [ hs, -hs, 0],
        [ hs,  hs, 0],
        [-hs,  hs, 0],
      ];

      for (let k = 0; k < 4; k++) {
        p.set(corners[k][0], corners[k][1], corners[k][2]).applyQuaternion(q);
        p.x += cx; p.y += cy; p.z += cz;
        positions.push(p.x, p.y, p.z);

        // Ghibli Normal Transfer: blend outward lobe-sphere normal + overall crown-sphere normal!
        nLobe.set(p.x - lb.center.x, (p.y - lb.center.y) * 1.15, p.z - lb.center.z).normalize();
        nCrown.set(p.x - crownCenter.x, (p.y - crownCenter.y) * 1.15, p.z - crownCenter.z).normalize();
        nLobe.lerp(nCrown, 0.45).normalize();
        normals.push(nLobe.x, nLobe.y, nLobe.z);

        uvs.push(cornerUV[k][0], cornerUV[k][1]);
        const h01 = Math.max(0, Math.min(1, (p.y - minY) / Math.max(0.01, maxY - minY)));
        heights.push(h01);
        phases.push(cardPhase);
      }

      indices.push(vBase, vBase + 1, vBase + 2, vBase, vBase + 2, vBase + 3);
      vBase += 4;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal',   new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv',       new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aHeight',  new THREE.Float32BufferAttribute(heights, 1));
  geo.setAttribute('aPhase',   new THREE.Float32BufferAttribute(phases, 1));
  geo.setIndex(indices);
  geo.computeBoundingSphere();
  return geo;
}

// Painterly Studio Ghibli Foliage Material (Spherical-Normal 3-Stop Color Ramp + Backlit Subsurface + Wind Flutter!)
function createGhibliFoliageMaterial(leafTex, shadowHex, midHex, sunHex, rimHex) {
  const mat = new THREE.MeshStandardMaterial({
    map: leafTex,
    alphaTest: 0.40,
    side: THREE.DoubleSide,
    roughness: 0.88,
    metalness: 0.0,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime      = windUniforms.uTime;
    shader.uniforms.uSunDir    = { value: SUN_DIR.clone() };
    shader.uniforms.uShadowCol = { value: new THREE.Color(shadowHex) };
    shader.uniforms.uMidCol    = { value: new THREE.Color(midHex) };
    shader.uniforms.uSunCol    = { value: new THREE.Color(sunHex) };
    shader.uniforms.uRimCol    = { value: new THREE.Color(rimHex) };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aHeight;
        attribute float aPhase;
        uniform float uTime;
        varying vec3 vCrownNormal;
        varying vec3 vWorldPosF;
        varying float vCrownH;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        // Gentle individual-leaf wind flutter & whole-tree summer breeze sway!
        vec4 iw = instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        float gust = sin(uTime * 1.65 + iw.x * 0.16 + iw.z * 0.14) * 0.11;
        float flutter = sin(uTime * 3.4 + aPhase + iw.x * 0.5) * 0.045;
        transformed.x += (gust * aHeight + flutter);
        transformed.y += cos(uTime * 2.9 + aPhase) * 0.025;
        transformed.z += (gust * 0.65 * aHeight - flutter * 0.7);
        vCrownH = aHeight;
        vCrownNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * objectNormal);
        vWorldPosF = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uShadowCol;
        uniform vec3 uMidCol;
        uniform vec3 uSunCol;
        uniform vec3 uRimCol;
        varying vec3 vCrownNormal;
        varying vec3 vWorldPosF;
        varying float vCrownH;`
      )
      .replace(
        '#include <normal_fragment_begin>',
        `#include <normal_fragment_begin>
        // Keep transferred spherical crown normal pointing outward on BOTH sides of double-sided leaf cards!
        normal = normalize(vNormal);`
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec4 sampledDiffuseColor = texture2D( map, vMapUv );
          diffuseColor.a *= sampledDiffuseColor.a;

          // Painterly Studio Ghibli Spherical-Normal Lighting & Subsurface Translucency!
          vec3 gN = normalize(vCrownNormal);
          vec3 gL = normalize(uSunDir);
          vec3 gV = normalize(cameraPosition - vWorldPosF);

          // Soft wrapped directional light across the spherical foliage clouds
          float gNdl = dot(gN, gL);
          float sunWrap = smoothstep(-0.42, 0.80, gNdl);
          float leafTone = sampledDiffuseColor.r;
          float lit = clamp(sunWrap * 0.56 + vCrownH * 0.30 + (leafTone - 0.72) * 0.55, 0.0, 1.0);

          vec3 ghibliCol = mix(uShadowCol, uMidCol, smoothstep(0.10, 0.54, lit));
          ghibliCol = mix(ghibliCol, uSunCol, smoothstep(0.50, 0.90, lit));

          // Warm golden sunlit subsurface translucency when sun shines through outer leaves!
          float backLight = pow(max(dot(gV, -gL), 0.0), 3.0) * smoothstep(0.35, 0.95, vCrownH + leafTone * 0.3);
          float rimGlow   = pow(1.0 - abs(dot(gN, gV)), 2.2) * smoothstep(-0.1, 0.8, gNdl);
          ghibliCol = mix(ghibliCol, uRimCol, clamp(backLight * 0.45 + rimGlow * 0.28, 0.0, 0.65));

          diffuseColor.rgb = ghibliCol;
        #endif`
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        // Soft airy Ghibli skylight scatter keeps shaded foliage lush blue-emerald instead of dark gray!
        totalEmissiveRadiance += diffuseColor.rgb * 0.22;`
      );
  };

  // Custom alpha-cutout depth material so individual leaf clusters cast dappled Ghibli shadows!
  const depthMat = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map: leafTex,
    alphaTest: 0.42,
    side: THREE.DoubleSide,
  });

  return { mat, depthMat };
}

// ============================================================================
// 8B. GPU-Driven Procedural Meadow Grass & Artisan SVG Wildflower Drifts!
//     Reads the EXACT landscape shader height/mask grid (RGBA32F DataTexture) on
//     a toroidal world-snapped grid around the camera -> zero brute-force placement,
//     ~49,000 opaque curved grass blades in 1 draw call (zero overdraw!) + curved
//     mesh flower stalks & 4-species Artisan SVG blossoms moving in rolling wind waves!
// ============================================================================
function buildLandscapeDataTexture() {
  const stride = TERRAIN_SEGS + 1;
  const posAttr = terrainGeoRef.attributes.position;
  const nrmAttr = terrainGeoRef.attributes.normal;
  const data = new Float32Array(stride * stride * 4);

  const smoothstepJS = (e0, e1, x) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };

  for (let iz = 0; iz < stride; iz++) {
    for (let ix = 0; ix < stride; ix++) {
      const i = iz * stride + ix;
      const x = posAttr.getX(i);
      const y = posAttr.getY(i);
      const z = posAttr.getZ(i);
      const nrmY = nrmAttr.getY(i);

      const ballast = terrainMasksRef[i * 3];
      const sand    = terrainMasksRef[i * 3 + 1];
      const road    = terrainMasksRef[i * 3 + 2];

      let suit = smoothstepJS(WATER_Y + 0.45, WATER_Y + 1.25, y);
      suit *= 1.0 - smoothstepJS(0.08, 0.30, ballast);
      suit *= 1.0 - smoothstepJS(0.20, 0.55, sand);
      suit *= 1.0 - smoothstepJS(0.08, 0.32, road);
      suit *= 1.0 - smoothstepJS(0.18, 0.34, 1.0 - nrmY);

      // Keep station platform, torii shrine pad, and both farmhouses grass-free
      if (Math.hypot(x - stationPos.x, z - stationPos.z) < 7.8) suit = 0;
      if (Math.hypot(x - shrinePos.x,  z - shrinePos.z)  < 4.0) suit = 0;
      if (Math.hypot(x - (-74),        z - 12)           < 6.8) suit = 0;
      if (Math.hypot(x - (-10),        z - 16)           < 6.8) suit = 0;

      const idx4 = i * 4;
      data[idx4]     = y;
      data[idx4 + 1] = suit;
      data[idx4 + 2] = nrmY;
      data[idx4 + 3] = suit;
    }
  }

  const tex = new THREE.DataTexture(data, stride, stride, THREE.RGBAFormat, THREE.FloatType);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

const MEADOW_GLSL_COMMON = `
  uniform sampler2D uLandscapeData;
  uniform vec2 uCameraXZ;
  uniform float uTime;
  uniform float uTerrainSize;
  uniform float uTerrainSegs;
  uniform float uCellSize;
  uniform float uFieldSize;
  uniform float uFieldHalf;
  uniform float uGrassRange;

  vec4 meadowHash4(vec2 p) {
    vec4 p4 = fract(vec4(p.xyxy) * vec4(0.1031, 0.1030, 0.0973, 0.1099));
    p4 += dot(p4, p4.wzxy + 33.33);
    return fract((p4.xxyz + p4.yzzw) * p4.zywx);
  }

  float meadowNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = fract(sin(dot(i, vec2(127.1, 311.7))) * 43758.5453);
    float b = fract(sin(dot(i + vec2(1.0, 0.0), vec2(127.1, 311.7))) * 43758.5453);
    float c = fract(sin(dot(i + vec2(0.0, 1.0), vec2(127.1, 311.7))) * 43758.5453);
    float d = fract(sin(dot(i + vec2(1.0, 1.0), vec2(127.1, 311.7))) * 43758.5453);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  vec4 sampleLandscape(vec2 xz) {
    vec2 g = (xz / uTerrainSize + 0.5) * uTerrainSegs;
    if (g.x < 1.0 || g.y < 1.0 || g.x > uTerrainSegs - 2.0 || g.y > uTerrainSegs - 2.0) {
      return vec4(0.0);
    }
    ivec2 i0 = ivec2(floor(g));
    ivec2 i1 = i0 + ivec2(1);
    vec2 f = fract(g);
    vec4 d00 = texelFetch(uLandscapeData, i0, 0);
    vec4 d10 = texelFetch(uLandscapeData, ivec2(i1.x, i0.y), 0);
    vec4 d01 = texelFetch(uLandscapeData, ivec2(i0.x, i1.y), 0);
    vec4 d11 = texelFetch(uLandscapeData, i1, 0);
    return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
  }

  // Rolling Studio Ghibli world-space wind gust wave (synced 1:1 with the landscape shader!)
  float evalWindGust(vec2 worldXZ) {
    vec2 windDir = vec2(0.82, 0.57);
    float w = meadowNoise(worldXZ * 0.042 - windDir * uTime * 0.95) * 0.68
            + meadowNoise(worldXZ * 0.095 - windDir * uTime * 1.65 + vec2(3.1, 1.7)) * 0.32;
    return smoothstep(0.26, 0.88, w);
  }
`;

// Opaque 3-blade curved mesh grass tuft (15 verts, 9 tris -> zero alpha overdraw!)
function createGrassTuftGeometry() {
  const positions = [];
  const normals = [];
  const bladeTs = [];
  const indices = [];

  const specs = [
    { ox:  0.00, oz:  0.00, yaw: 0.25, h: 0.58, w: 0.086, lean: 0.14 },
    { ox:  0.15, oz: -0.09, yaw: 2.35, h: 0.48, w: 0.076, lean: 0.13 },
    { ox: -0.14, oz:  0.11, yaw: 4.35, h: 0.53, w: 0.080, lean: 0.15 },
  ];

  let vBase = 0;
  for (const b of specs) {
    const cy = Math.cos(b.yaw), sy = Math.sin(b.yaw);
    const addV = (across, height, fwd, t) => {
      positions.push(
        b.ox + cy * across - sy * fwd,
        height,
        b.oz + sy * across + cy * fwd
      );
      normals.push(0, 1, 0);
      bladeTs.push(t);
    };

    const hw0 = b.w * 0.5;
    const hw1 = b.w * 0.30;
    addV(-hw0, -0.04, 0.0, 0.0);
    addV( hw0, -0.04, 0.0, 0.0);
    addV(-hw1, b.h * 0.52, b.lean * 0.34, 0.52);
    addV( hw1, b.h * 0.52, b.lean * 0.34, 0.52);
    addV( 0.0, b.h,        b.lean,        1.0);

    indices.push(
      vBase + 0, vBase + 1, vBase + 2,
      vBase + 1, vBase + 3, vBase + 2,
      vBase + 2, vBase + 3, vBase + 4
    );
    vBase += 5;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal',   new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('aBladeT',  new THREE.Float32BufferAttribute(bladeTs, 1));
  geo.setIndex(indices);
  return geo;
}

// Slender opaque curved flower stalk + 2 tiny basal leaves (zero overdraw!)
function createFlowerStalkGeometry() {
  const positions = [];
  const normals = [];
  const stemTs = [];
  const indices = [];

  let vBase = 0;
  const addRibbon = (yaw, h, w0, w1, lean) => {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const addV = (across, height, fwd, t) => {
      positions.push(cy * across - sy * fwd, height, sy * across + cy * fwd);
      normals.push(0, 1, 0);
      stemTs.push(t);
    };
    addV(-w0, -0.04, 0.0, 0.0);
    addV( w0, -0.04, 0.0, 0.0);
    addV(-w1, h * 0.52, lean * 0.38, 0.52);
    addV( w1, h * 0.52, lean * 0.38, 0.52);
    addV( 0.0, h, lean, 1.0);
    indices.push(
      vBase + 0, vBase + 1, vBase + 2,
      vBase + 1, vBase + 3, vBase + 2,
      vBase + 2, vBase + 3, vBase + 4
    );
    vBase += 5;
  };

  addRibbon(0.0,  0.48, 0.015, 0.009, 0.03);
  addRibbon(1.57, 0.48, 0.015, 0.009, 0.03);
  addRibbon(0.6,  0.24, 0.026, 0.016, 0.14);
  addRibbon(3.7,  0.22, 0.024, 0.014, 0.13);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal',   new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('aStemT',   new THREE.Float32BufferAttribute(stemTs, 1));
  geo.setIndex(indices);
  return geo;
}

// Gently cupped 4-triangle blossom head for our 2x2 Artisan SVG wildflower atlas!
function createFlowerBlossomGeometry() {
  const r = 0.145;
  const cup = 0.026;
  const raw = [
    [ 0,  0,  0,   0.5, 0.5],
    [-r,  cup, -r, 0.0, 0.0],
    [ r,  cup, -r, 1.0, 0.0],
    [ r,  cup,  r, 1.0, 1.0],
    [-r,  cup,  r, 0.0, 1.0],
  ];
  const tilt = 0.46; // ~26 deg sunny nod so flowers read beautifully from low handcar views!
  const ct = Math.cos(tilt), st = Math.sin(tilt);
  const positions = [], normals = [], uvs = [];
  for (const [x, y, z, u, v] of raw) {
    const ry = y * ct - z * st;
    const rz = y * st + z * ct;
    positions.push(x, ry, rz);
    normals.push(0, 1, 0);
    uvs.push(u, v);
  }
  const indices = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal',   new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv',       new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

function makeToroidalGridAttr(gridN) {
  const arr = new Float32Array(gridN * gridN * 2);
  let k = 0;
  for (let iz = 0; iz < gridN; iz++) {
    for (let ix = 0; ix < gridN; ix++) {
      arr[k++] = ix;
      arr[k++] = iz;
    }
  }
  return new THREE.InstancedBufferAttribute(arr, 2);
}

function buildGPUMeadowAndFlowers(wildflowerTex) {
  const landscapeDataTex = buildLandscapeDataTexture();
  const ident = new THREE.Matrix4();

  // 1. GPU Toroidal Wind-Swept Mesh Grass Field (152x152 = 23,104 tufts = 69,312 blades, 1 draw call!)
  const G_N = 152;
  const G_CELL = 0.60;
  const G_FIELD = G_N * G_CELL;
  const grassGeo = createGrassTuftGeometry();
  grassGeo.setAttribute('aGridCell', makeToroidalGridAttr(G_N));

  const grassMat = new THREE.MeshStandardMaterial({
    color: '#ffffff',
    roughness: 0.86,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });

  grassMat.onBeforeCompile = (shader) => {
    shader.uniforms.uLandscapeData = { value: landscapeDataTex };
    shader.uniforms.uCameraXZ      = meadowUniforms.uCameraXZ;
    shader.uniforms.uTime          = windUniforms.uTime;
    shader.uniforms.uTerrainSize   = { value: TERRAIN_W };
    shader.uniforms.uTerrainSegs   = { value: TERRAIN_SEGS };
    shader.uniforms.uCellSize      = { value: G_CELL };
    shader.uniforms.uFieldSize     = { value: G_FIELD };
    shader.uniforms.uFieldHalf     = { value: G_FIELD * 0.5 };
    shader.uniforms.uGrassRange    = meadowUniforms.uGrassRange;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec2 aGridCell;
        attribute float aBladeT;
        varying float vBladeT;
        varying float vGust;
        varying float vMacro;
        varying float vTint;
        ${MEADOW_GLSL_COMMON}`
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
        vec2 gBasePos = aGridCell * uCellSize;
        vec2 gDelta = mod(gBasePos - uCameraXZ + uFieldHalf, uFieldSize) - uFieldHalf;
        vec2 gSnapped = uCameraXZ + gDelta;
        vec2 gCellId = floor(gSnapped / uCellSize + 0.5);
        vec4 gRnd = meadowHash4(gCellId);
        vec2 gWorldXZ = (gCellId + (gRnd.xy - 0.5) * 0.86) * uCellSize;

        vec4 gLand = sampleLandscape(gWorldXZ);
        float gDist = length(gWorldXZ - uCameraXZ);
        float gMaxD = uFieldHalf * uGrassRange;
        float gDistFade = smoothstep(gMaxD, max(4.0, gMaxD - 9.0), gDist);
        float gSuit = gLand.g * gDistFade;
        float gMacro = meadowNoise(gWorldXZ * 0.045) * 0.65 + meadowNoise(gWorldXZ * 0.14) * 0.35;
        float gGust = evalWindGust(gWorldXZ);

        vec2 wDir = vec2(0.82, 0.57);
        objectNormal = normalize(vec3(wDir.x * gGust * 0.32, 1.0, wDir.y * gGust * 0.32));`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        float hScale = (0.68 + gRnd.w * 0.72) * (0.82 + gMacro * 0.36);
        float effScale = (gSuit > 0.08) ? smoothstep(0.08, 0.38, gSuit) * hScale : 0.0;

        float yaw = gRnd.z * 6.2831853;
        float cy = cos(yaw), sy = sin(yaw);
        vec3 lp = vec3(
          (position.x * cy - position.z * sy) * effScale,
          position.y * effScale,
          (position.x * sy + position.z * cy) * effScale
        );

        float flutter = sin(uTime * 3.8 + gRnd.z * 14.0 + dot(gWorldXZ, vec2(0.32, 0.24))) * 0.07;
        float bend = (0.14 + gGust * 0.58 + flutter) * aBladeT * aBladeT * effScale;
        lp.x += wDir.x * bend;
        lp.z += wDir.y * bend;
        lp.y -= bend * 0.34;

        transformed = vec3(gWorldXZ.x + lp.x, gLand.r + lp.y, gWorldXZ.y + lp.z);
        vBladeT = aBladeT;
        vGust = gGust;
        vMacro = gMacro;
        vTint = gRnd.w;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vBladeT;
        varying float vGust;
        varying float vMacro;
        varying float vTint;`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        // Seamless Studio Ghibli meadow palette: root blends right into the sunlit ground (zero dark stubs!),
        // rising into luminous golden-lime sunlit tips that shimmer when wind waves roll across!
        vec3 meadowTint = mix(vec3(0.84, 0.96, 0.78), vec3(1.12, 1.09, 0.86), vMacro);
        vec3 rootCol = vec3(0.14, 0.35, 0.06) * meadowTint;
        vec3 midCol  = vec3(0.24, 0.54, 0.09) * meadowTint;
        vec3 tipCol  = mix(vec3(0.42, 0.72, 0.14), vec3(0.68, 0.84, 0.22), vTint * 0.5 + vMacro * 0.5) * meadowTint;
        vec3 gustCol = vec3(0.76, 0.90, 0.28);

        vec3 col = mix(rootCol, midCol, smoothstep(0.0, 0.46, vBladeT));
        col = mix(col, tipCol, smoothstep(0.40, 1.0, vBladeT));
        col = mix(col, gustCol, vGust * vBladeT * 0.62);
        diffuseColor.rgb *= col;`
      )
      .replace(
        '#include <normal_fragment_begin>',
        `#include <normal_fragment_begin>
        // Keep both sides of every blade lit softly from above (no dark back-face flip!)
        normal = normalize(vNormal);`
      );
  };

  const grassInst = new THREE.InstancedMesh(grassGeo, grassMat, G_N * G_N);
  grassInst.castShadow = false;
  grassInst.receiveShadow = true;
  grassInst.frustumCulled = false;
  for (let i = 0; i < G_N * G_N; i++) grassInst.setMatrixAt(i, ident);
  grassInst.instanceMatrix.needsUpdate = true;
  scene.add(grassInst);

  // 2. GPU Toroidal Wildflower Drifts: Curved Opaque Mesh Stalks + 4-Species Artisan SVG Blossoms!
  const F_N = 68;
  const F_CELL = 1.05;
  const F_FIELD = F_N * F_CELL;
  const flowerGridAttr = makeToroidalGridAttr(F_N);

  const FLOWER_PLACEMENT_GLSL = `
    vec2 fBasePos = aGridCell * uCellSize;
    vec2 fDelta = mod(fBasePos - uCameraXZ + uFieldHalf, uFieldSize) - uFieldHalf;
    vec2 fSnapped = uCameraXZ + fDelta;
    vec2 fCellId = floor(fSnapped / uCellSize + 0.5);
    vec4 fRnd = meadowHash4(fCellId + vec2(41.7, -19.3));
    vec2 fWorldXZ = (fCellId + (fRnd.xy - 0.5) * 0.84) * uCellSize;

    vec4 fLand = sampleLandscape(fWorldXZ);
    float fDist = length(fWorldXZ - uCameraXZ);
    float fMaxD = uFieldHalf * uGrassRange;
    float fDistFade = smoothstep(fMaxD, max(4.0, fMaxD - 8.0), fDist);
    float fDrift = meadowNoise(fWorldXZ * 0.11 + vec2(4.7, -3.2)) * 0.65
                 + meadowNoise(fWorldXZ * 0.24 + vec2(-2.1, 6.3)) * 0.35;
    float fPresent = step(0.46, fDrift + (fRnd.z - 0.5) * 0.24);
    float fSuit = fLand.g * fDistFade * fPresent;
    float fScale = (fSuit > 0.18) ? smoothstep(0.18, 0.52, fSuit) * (0.78 + fRnd.w * 0.58) : 0.0;

    float fGust = evalWindGust(fWorldXZ);
    vec2 fWDir = vec2(0.82, 0.57);
    float fFlutter = sin(uTime * 3.5 + fRnd.z * 11.0 + dot(fWorldXZ, vec2(0.30, 0.22))) * 0.06;
    float fBendBase = (0.12 + fGust * 0.50 + fFlutter) * fScale;
    float fYaw = fRnd.z * 6.2831853;
    float fCy = cos(fYaw), fSy = sin(fYaw);
  `;

  // 2A. Opaque curved mesh flower stalks & basal leaves (1 draw call, zero overdraw!)
  const stalkGeo = createFlowerStalkGeometry();
  stalkGeo.setAttribute('aGridCell', flowerGridAttr);
  const stalkMat = new THREE.MeshStandardMaterial({
    color: '#ffffff',
    roughness: 0.85,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  stalkMat.onBeforeCompile = (shader) => {
    shader.uniforms.uLandscapeData = { value: landscapeDataTex };
    shader.uniforms.uCameraXZ      = meadowUniforms.uCameraXZ;
    shader.uniforms.uTime          = windUniforms.uTime;
    shader.uniforms.uTerrainSize   = { value: TERRAIN_W };
    shader.uniforms.uTerrainSegs   = { value: TERRAIN_SEGS };
    shader.uniforms.uCellSize      = { value: F_CELL };
    shader.uniforms.uFieldSize     = { value: F_FIELD };
    shader.uniforms.uFieldHalf     = { value: F_FIELD * 0.5 };
    shader.uniforms.uGrassRange    = meadowUniforms.uGrassRange;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec2 aGridCell;
        attribute float aStemT;
        varying float vStemT;
        ${MEADOW_GLSL_COMMON}`
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
        ${FLOWER_PLACEMENT_GLSL}
        objectNormal = vec3(0.0, 1.0, 0.0);`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vec3 sp = vec3(
          (position.x * fCy - position.z * fSy) * fScale,
          position.y * fScale,
          (position.x * fSy + position.z * fCy) * fScale
        );
        float sb = fBendBase * aStemT * aStemT;
        sp.x += fWDir.x * sb;
        sp.z += fWDir.y * sb;
        sp.y -= sb * 0.30;
        transformed = vec3(fWorldXZ.x + sp.x, fLand.r + sp.y, fWorldXZ.y + sp.z);
        vStemT = aStemT;`
      );
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying float vStemT;`)
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        diffuseColor.rgb *= mix(vec3(0.13, 0.34, 0.06), vec3(0.28, 0.58, 0.12), vStemT);`
      )
      .replace(
        '#include <normal_fragment_begin>',
        `#include <normal_fragment_begin>
        normal = normalize(vNormal);`
      );
  };

  const stalkInst = new THREE.InstancedMesh(stalkGeo, stalkMat, F_N * F_N);
  stalkInst.castShadow = false;
  stalkInst.receiveShadow = true;
  stalkInst.frustumCulled = false;
  for (let i = 0; i < F_N * F_N; i++) stalkInst.setMatrixAt(i, ident);
  stalkInst.instanceMatrix.needsUpdate = true;
  scene.add(stalkInst);

  // 2B. Crisp Artisan SVG 4-Species Flower Blossoms (locked to exact swaying stalk tips!)
  wildflowerTex.wrapS = THREE.ClampToEdgeWrapping;
  wildflowerTex.wrapT = THREE.ClampToEdgeWrapping;
  wildflowerTex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());

  const blossomGeo = createFlowerBlossomGeometry();
  blossomGeo.setAttribute('aGridCell', flowerGridAttr);
  const blossomMat = new THREE.MeshStandardMaterial({
    map: wildflowerTex,
    alphaTest: 0.45,
    roughness: 0.78,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  blossomMat.onBeforeCompile = (shader) => {
    shader.uniforms.uLandscapeData = { value: landscapeDataTex };
    shader.uniforms.uCameraXZ      = meadowUniforms.uCameraXZ;
    shader.uniforms.uTime          = windUniforms.uTime;
    shader.uniforms.uTerrainSize   = { value: TERRAIN_W };
    shader.uniforms.uTerrainSegs   = { value: TERRAIN_SEGS };
    shader.uniforms.uCellSize      = { value: F_CELL };
    shader.uniforms.uFieldSize     = { value: F_FIELD };
    shader.uniforms.uFieldHalf     = { value: F_FIELD * 0.5 };
    shader.uniforms.uGrassRange    = meadowUniforms.uGrassRange;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec2 aGridCell;
        varying vec2 vAtlasUv;
        ${MEADOW_GLSL_COMMON}`
      )
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
        ${FLOWER_PLACEMENT_GLSL}
        objectNormal = vec3(0.0, 1.0, 0.0);`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        float spPatch = meadowNoise(fWorldXZ * 0.075 + vec2(-9.1, 6.4)) * 0.78 + fRnd.x * 0.22;
        float spIdx = floor(clamp(spPatch * 4.0, 0.0, 3.999));
        float colCell = mod(spIdx, 2.0);
        float rowCell = floor(spIdx * 0.5);
        vAtlasUv = vec2(colCell * 0.5 + 0.008 + uv.x * 0.484, rowCell * 0.5 + 0.008 + uv.y * 0.484);

        float tipY = 0.48 * fScale - fBendBase * 0.30;
        float tipX = (-fSy * 0.03) * fScale + fWDir.x * fBendBase;
        float tipZ = ( fCy * 0.03) * fScale + fWDir.y * fBendBase;

        float bScale = fScale * (0.95 + fRnd.y * 0.38);
        vec3 bp = vec3(
          (position.x * fCy - position.z * fSy) * bScale,
          position.y * bScale,
          (position.x * fSy + position.z * fCy) * bScale
        );
        transformed = vec3(fWorldXZ.x + tipX + bp.x, fLand.r + tipY + bp.y, fWorldXZ.y + tipZ + bp.z);`
      );
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nvarying vec2 vAtlasUv;`)
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec4 sampledDiffuseColor = texture2D( map, vAtlasUv );
          diffuseColor *= sampledDiffuseColor;
        #endif`
      )
      .replace(
        '#include <normal_fragment_begin>',
        `#include <normal_fragment_begin>
        normal = normalize(vNormal);`
      );
  };

  const blossomInst = new THREE.InstancedMesh(blossomGeo, blossomMat, F_N * F_N);
  blossomInst.castShadow = false;
  blossomInst.receiveShadow = true;
  blossomInst.frustumCulled = false;
  for (let i = 0; i < F_N * F_N; i++) blossomInst.setMatrixAt(i, ident);
  blossomInst.instanceMatrix.needsUpdate = true;
  scene.add(blossomInst);
}

let foliageTreeCount = 0;

function buildLushFoliage(leafTex, cypressTex, wildflowerTex) {
  const rand = mulberry32(2026);

  // 1. Build reusable Ghibli Broadleaf & Cypress Canopy Geometries (spherical-normal leaf bouquets!)
  const broadCanopyGeo = createGhibliCanopyGeometry([
    { center: new THREE.Vector3( 0.04, 4.95,  0.08), rx: 1.55, ry: 1.25, rz: 1.50, cards: 24, cardSize: 1.65, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3( 1.25, 4.05,  0.65), rx: 1.35, ry: 1.05, rz: 1.30, cards: 18, cardSize: 1.55, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3(-1.18, 4.10,  0.54), rx: 1.35, ry: 1.08, rz: 1.30, cards: 18, cardSize: 1.55, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3( 0.56, 4.15, -1.10), rx: 1.38, ry: 1.05, rz: 1.32, cards: 18, cardSize: 1.55, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3(-0.88, 4.18, -0.90), rx: 1.28, ry: 1.02, rz: 1.25, cards: 16, cardSize: 1.50, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3( 0.06, 4.25,  0.02), rx: 1.45, ry: 1.15, rz: 1.40, cards: 16, cardSize: 1.65, innerMin: 0.20, upright: false },
  ], 101);

  const cypressCanopyGeo = createGhibliCanopyGeometry([
    { center: new THREE.Vector3(0, 2.25, 0), rx: 1.05, ry: 0.95, rz: 1.05, cards: 18, cardSize: 1.45, innerMin: 0.30, upright: true },
    { center: new THREE.Vector3(0, 3.65, 0), rx: 0.92, ry: 0.95, rz: 0.92, cards: 16, cardSize: 1.38, innerMin: 0.30, upright: true },
    { center: new THREE.Vector3(0, 5.05, 0), rx: 0.76, ry: 0.90, rz: 0.76, cards: 14, cardSize: 1.28, innerMin: 0.25, upright: true },
    { center: new THREE.Vector3(0, 6.35, 0), rx: 0.56, ry: 0.85, rz: 0.56, cards: 12, cardSize: 1.18, innerMin: 0.20, upright: true },
    { center: new THREE.Vector3(0, 7.55, 0), rx: 0.34, ry: 0.75, rz: 0.34, cards: 10, cardSize: 1.05, innerMin: 0.15, upright: true },
  ], 202);

  const bushCanopyGeo = createGhibliCanopyGeometry([
    { center: new THREE.Vector3( 0.00, 0.56,  0.00), rx: 0.78, ry: 0.52, rz: 0.72, cards: 14, cardSize: 0.95, innerMin: 0.25, upright: false },
    { center: new THREE.Vector3( 0.54, 0.44,  0.22), rx: 0.55, ry: 0.40, rz: 0.52, cards: 10, cardSize: 0.85, innerMin: 0.25, upright: false },
    { center: new THREE.Vector3(-0.50, 0.46, -0.20), rx: 0.56, ry: 0.42, rz: 0.52, cards: 10, cardSize: 0.85, innerMin: 0.25, upright: false },
  ], 303);

  // 4 Painterly Studio Ghibli Foliage Colorways (matched directly to our concept image!)
  const matEmerald = createGhibliFoliageMaterial(leafTex,    '#184a30', '#3d8f34', '#9ed84a', '#e2f67e');
  const matGold    = createGhibliFoliageMaterial(leafTex,    '#3d5822', '#82a828', '#f2cc42', '#fff08c');
  const matAutumn  = createGhibliFoliageMaterial(leafTex,    '#662218', '#cc5022', '#f8be40', '#ffe480');
  const matCypress = createGhibliFoliageMaterial(cypressTex, '#123934', '#266846', '#66b468', '#a8de8a');
  const matBush    = createGhibliFoliageMaterial(leafTex,    '#1e542e', '#4aa038', '#a4dc52', '#e4f884');

  // Collect matrices per tree colorway for ultra-fast InstancedMesh rendering!
  const broadTrunks = [];
  const cypressTrunks = [];
  const emeraldMats = [];
  const goldMats = [];
  const autumnMats = [];

  const dummy = new THREE.Object3D();
  const pushTree = (x, z, typeIdx, scale) => {
    const y = getTerrainHeight(x, z);
    if (y < WATER_Y + 1.0) return false;
    dummy.position.set(x, y - 0.16, z);
    dummy.rotation.set(0, rand() * Math.PI * 2, 0);
    dummy.scale.setScalar(scale);
    dummy.updateMatrix();
    const m = dummy.matrix.clone();

    if (typeIdx === 2) {
      cypressTrunks.push(m);
    } else {
      broadTrunks.push(m);
      if (typeIdx === 0) emeraldMats.push(m);
      else if (typeIdx === 1) goldMats.push(m);
      else autumnMats.push(m);
    }
    foliageTreeCount++;
    return true;
  };

  // Curated lush hero groves framing EVERY iconic vista closely matching our concept art!
  const heroSpots = [
    // Rich golden/emerald/cypress treeline crowning the hillside RIGHT above the curved red brick wall!
    { x:  -8, z:  64, type: 0, s: 1.35 },
    { x:   2, z:  65, type: 2, s: 1.32 },
    { x:   9, z:  64, type: 1, s: 1.42 },
    { x:  16, z:  63, type: 2, s: 1.38 },
    { x:  23, z:  62, type: 0, s: 1.42 },
    { x:  30, z:  60, type: 1, s: 1.52 },
    { x:  37, z:  57, type: 2, s: 1.44 },
    { x:  44, z:  52, type: 0, s: 1.38 },
    { x:  50, z:  46, type: 1, s: 1.45 },
    { x:  56, z:  40, type: 2, s: 1.35 },
    { x:  61, z:  32, type: 0, s: 1.40 },
    { x:  64, z:  22, type: 1, s: 1.34 },
    { x:  65, z:  14, type: 2, s: 1.30 },
    // Lush emerald canopy framing Natsuyama Station behind the timber shelter!
    { x: -11, z:  43, type: 0, s: 1.40 },
    { x:  -5, z:  41, type: 0, s: 1.28 },
    { x:   4, z:  42, type: 1, s: 1.25 },
    { x:  11, z:  44, type: 0, s: 1.32 },
    // Dense scenic trees flanking BOTH Stone Viaduct riverbanks!
    { x:  44, z:   9, type: 0, s: 1.36 },
    { x:  66, z:   6, type: 1, s: 1.38 },
    { x:  12, z: -42, type: 0, s: 1.40 },
    { x:  28, z: -58, type: 2, s: 1.36 },
    { x:  36, z: -56, type: 0, s: 1.38 },
    // Autumn maples & cypresses crowning the Hillside Torii Shrine!
    { x: -14, z: -72, type: 3, s: 1.38 },
    { x: -24, z: -71, type: 3, s: 1.32 },
    { x: -18, z: -77, type: 2, s: 1.40 },
    { x:  -8, z: -73, type: 0, s: 1.34 },
    { x: -30, z: -66, type: 1, s: 1.30 },
    // Cozy grove framing the Crossing Farmhouse!
    { x: -82, z:  18, type: 0, s: 1.42 },
    { x: -78, z:   1, type: 1, s: 1.32 },
    { x: -66, z:  22, type: 2, s: 1.36 },
  ];

  for (const s of heroSpots) pushTree(s.x, s.z, s.type, s.s);

  // Lightweight distant hillside forest canopies (30-36 cards, castShadow=false -> 650+ forested hill trees at ~0 GPU cost!)
  const farBroadCanopyGeo = createGhibliCanopyGeometry([
    { center: new THREE.Vector3( 0.00, 4.85,  0.00), rx: 1.85, ry: 1.40, rz: 1.85, cards: 14, cardSize: 2.15, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3( 1.15, 3.95,  0.60), rx: 1.50, ry: 1.15, rz: 1.45, cards: 8,  cardSize: 1.95, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3(-1.10, 4.00, -0.55), rx: 1.50, ry: 1.15, rz: 1.45, cards: 8,  cardSize: 1.95, innerMin: 0.35, upright: false },
    { center: new THREE.Vector3(-0.30, 4.05,  1.05), rx: 1.45, ry: 1.10, rz: 1.45, cards: 6,  cardSize: 1.90, innerMin: 0.35, upright: false },
  ], 404);

  const farCypressCanopyGeo = createGhibliCanopyGeometry([
    { center: new THREE.Vector3(0, 2.40, 0), rx: 1.10, ry: 1.15, rz: 1.10, cards: 8, cardSize: 1.75, innerMin: 0.28, upright: true },
    { center: new THREE.Vector3(0, 4.45, 0), rx: 0.88, ry: 1.15, rz: 0.88, cards: 7, cardSize: 1.65, innerMin: 0.25, upright: true },
    { center: new THREE.Vector3(0, 6.45, 0), rx: 0.56, ry: 1.05, rz: 0.56, cards: 6, cardSize: 1.45, innerMin: 0.20, upright: true },
  ], 505);

  // Scatter 165 near/mid valley trees (keeping immediate trackside open & breezy!)
  let placed = 0;
  for (let tries = 0; tries < 1800 && placed < 165; tries++) {
    const x = (rand() - 0.5) * 195;
    const z = (rand() - 0.5) * 195;
    const y = getTerrainHeight(x, z);
    if (y < WATER_Y + 1.4 || y > 36) continue;
    const q = queryClosestTrack(x, z);
    if (q.dist < 7.8) continue; // Keep trackside airy & open!
    if (Math.hypot(x - stationPos.x, z - stationPos.z) < 11.0) continue;
    if (Math.hypot(x - shrinePos.x, z - shrinePos.z) < 7.5) continue;
    if (Math.hypot(x - (-74), z - 12) < 10.5) continue;
    if (Math.hypot(x - (-10), z - 16) < 10.5) continue;
    if (Math.hypot(x - crossingPos.x, z - crossingPos.z) < 14 && Math.abs(z - crossingPos.z) < 4.5) continue;

    let typeIdx = 0;
    const r = rand();
    if (z < -42 && x < 8 && r < 0.42) typeIdx = 3;
    else if (r < 0.48) typeIdx = 0;
    else if (r < 0.72) typeIdx = 1;
    else if (r < 0.92) typeIdx = 2;
    else typeIdx = 3;

    const sc = 0.98 + rand() * 0.68;
    if (pushTree(x, z, typeIdx, sc)) placed++;
  }

  // Carpet ALL surrounding rolling hills (r = 72..172m!) with 680 lightweight instanced Ghibli forest trees!
  const farBroadTrunks = [];
  const farCypressTrunks = [];
  const farEmeraldMats = [];
  const farGoldMats = [];
  const farAutumnMats = [];
  let hillPlaced = 0;
  for (let tries = 0; tries < 5200 && hillPlaced < 680; tries++) {
    const x = (rand() - 0.5) * 342;
    const z = (rand() - 0.5) * 342;
    const rCent = Math.hypot(x, z);
    if (rCent < 74) continue; // Focus on the surrounding rolling hills!
    const y = getTerrainHeight(x, z);
    if (y < WATER_Y + 2.2 || y > 44) continue;
    if (queryClosestTrack(x, z).dist < 9.5) continue;
    if (Math.hypot(x - (-74), z - 12) < 11.0) continue;
    // Avoid ultra-steep rocky river gorge cliff walls
    const sX = Math.abs(getTerrainHeight(x + 2, z) - getTerrainHeight(x - 2, z)) * 0.25;
    const sZ = Math.abs(getTerrainHeight(x, z + 2) - getTerrainHeight(x, z - 2)) * 0.25;
    if (Math.hypot(sX, sZ) > 0.68) continue;

    dummy.position.set(x, y - 0.35, z);
    dummy.rotation.set(0, rand() * Math.PI * 2, 0);
    dummy.scale.setScalar(1.25 + rand() * 1.05);
    dummy.updateMatrix();
    const m = dummy.matrix.clone();

    const rr = rand();
    if (rr < 0.26) {
      farCypressTrunks.push(m);
    } else {
      farBroadTrunks.push(m);
      if (rr < 0.70) farEmeraldMats.push(m);
      else if (rr < 0.89) farGoldMats.push(m);
      else farAutumnMats.push(m);
    }
    foliageTreeCount++;
    hillPlaced++;
  }

  // Helper to spawn an InstancedMesh from matrix array
  const addInstanced = (geo, mat, matrices, castShadow, depthMat = null) => {
    if (!matrices.length) return;
    const inst = new THREE.InstancedMesh(geo, mat, matrices.length);
    inst.castShadow = castShadow;
    inst.receiveShadow = true;
    if (depthMat) inst.customDepthMaterial = depthMat;
    for (let i = 0; i < matrices.length; i++) inst.setMatrixAt(i, matrices[i]);
    inst.instanceMatrix.needsUpdate = true;
    scene.add(inst);
  };

  // Instantiate smooth sculpted Artisan tree trunks for near/mid valley,
  // and ultra-lightweight 5-sided bark trunks for faraway hillside trees (r > 74m) -> saves ~1M+ triangles!
  const spawnModelInstanced = (key, matrices, castShadow = true) => {
    models.get(key).scene.traverse((o) => {
      if (o.isMesh) addInstanced(o.geometry, o.material, matrices, castShadow);
    });
  };
  spawnModelInstanced('tree_trunk_broad',   broadTrunks,   true);
  spawnModelInstanced('tree_trunk_cypress', cypressTrunks, true);

  const farBarkMat = new THREE.MeshStandardMaterial({
    color: '#5a3a26',
    roughness: 0.92,
    metalness: 0.0,
  });
  const farBroadTrunkGeo = new THREE.CylinderGeometry(0.18, 0.38, 4.1, 5);
  farBroadTrunkGeo.translate(0, 2.05, 0);
  const farCypressTrunkGeo = new THREE.CylinderGeometry(0.12, 0.30, 3.6, 5);
  farCypressTrunkGeo.translate(0, 1.8, 0);
  addInstanced(farBroadTrunkGeo,   farBarkMat, farBroadTrunks,   false);
  addInstanced(farCypressTrunkGeo, farBarkMat, farCypressTrunks, false);

  // Instantiate lush spherical-normal Ghibli leaf-card crowns (near full detail + distant hill forest!)
  addInstanced(broadCanopyGeo,      matEmerald.mat, emeraldMats,      true,  matEmerald.depthMat);
  addInstanced(broadCanopyGeo,      matGold.mat,    goldMats,         true,  matGold.depthMat);
  addInstanced(broadCanopyGeo,      matAutumn.mat,  autumnMats,       true,  matAutumn.depthMat);
  addInstanced(cypressCanopyGeo,    matCypress.mat, cypressTrunks,    true,  matCypress.depthMat);
  addInstanced(farBroadCanopyGeo,   matEmerald.mat, farEmeraldMats,   false);
  addInstanced(farBroadCanopyGeo,   matGold.mat,    farGoldMats,      false);
  addInstanced(farBroadCanopyGeo,   matAutumn.mat,  farAutumnMats,    false);
  addInstanced(farCypressCanopyGeo, matCypress.mat, farCypressTrunks, false);

  // Lush Painterly Spherical-Normal Meadow & Hillside Bushes (380 total — fills out the forested hill understory!)
  const crossRoadFrame = getTrackFrame(T_CROSSING);
  const isOnCrossingRoad = (x, z, padAlong = 4.6, maxAcross = 34) => {
    const dx = x - crossRoadFrame.pos.x;
    const dz = z - crossRoadFrame.pos.z;
    const along  = Math.abs(dx * crossRoadFrame.tan.x + dz * crossRoadFrame.tan.z);
    const across = Math.abs(dx * crossRoadFrame.right.x + dz * crossRoadFrame.right.z);
    return along < padAlong && across < maxAcross;
  };

  const bushMats = [];
  for (let i = 0; i < 950 && bushMats.length < 380; i++) {
    let x, z;
    if (rand() < 0.45) {
      const t = rand();
      if (isOnBridge(t)) continue;
      const fr = getTrackFrame(t);
      const side = rand() < 0.5 ? -1 : 1;
      const dist = 3.6 + rand() * 14.0;
      x = fr.pos.x + fr.right.x * side * dist;
      z = fr.pos.z + fr.right.z * side * dist;
    } else {
      x = (rand() - 0.5) * 320;
      z = (rand() - 0.5) * 320;
    }
    const y = getTerrainHeight(x, z);
    if (y < WATER_Y + 1.2 || y > 38 || queryClosestTrack(x, z).dist < 3.5) continue;
    if (getTerrainSlope(x, z) > 0.28) continue; // Never place bushes clinging to steep cliffs!
    if (isOnCrossingRoad(x, z, 4.8, 34)) continue; // Keep the country dirt road completely clear!
    if (Math.hypot(x - stationPos.x, z - stationPos.z) < 11.0) continue;
    if (Math.hypot(x - shrinePos.x,  z - shrinePos.z)  < 6.8) continue; // Keep Torii Shrine steps & gate bush-free!
    if (foxRoot && Math.hypot(x - foxRoot.position.x, z - foxRoot.position.z) < 3.5) continue;
    if (Math.hypot(x - (-74), z - 12) < 8.0 || Math.hypot(x - (-10), z - 16) < 8.0) continue;
    dummy.position.set(x, y - 0.18, z);
    dummy.rotation.set(0, rand() * Math.PI * 2, 0);
    dummy.scale.setScalar(0.95 + rand() * 1.15);
    dummy.updateMatrix();
    bushMats.push(dummy.matrix.clone());
  }
  addInstanced(bushCanopyGeo, matBush.mat, bushMats, false);

  // High-density sculpted granite boulders + GPU toroidal wind-swept meadow grass & SVG wildflowers!
  const scatterInstanced = (modelKey, targetCount, makeSpot, castShadow = false, swayAmp = 0) => {
    const root = models.get(modelKey).scene;
    const meshes = [];
    root.traverse((o) => { if (o.isMesh) meshes.push(o); });
    const matrices = [];
    for (let i = 0; i < targetCount * 3 && matrices.length < targetCount; i++) {
      if (makeSpot(dummy, i)) matrices.push(dummy.matrix.clone());
    }
    for (const src of meshes) {
      const mat = swayAmp > 0 ? applyWindSway(src.material, swayAmp) : src.material;
      addInstanced(src.geometry, mat, matrices, castShadow);
    }
  };

  scatterInstanced('meadow_rock', 70, (d) => {
    const x = (rand() - 0.5) * 230;
    const z = (rand() - 0.5) * 230;
    const y = getTerrainHeight(x, z);
    if (y < WATER_Y + 0.9 || y > 28 || queryClosestTrack(x, z).dist < 6.0) return false;
    if (getTerrainSlope(x, z) > 0.22) return false; // Only nestle boulders into gentle meadows, never steep slopes!
    if (isOnCrossingRoad(x, z, 5.2, 34)) return false; // Keep crossing dirt lane free of boulders!
    if (Math.hypot(x - stationPos.x, z - stationPos.z) < 8.5) return false;
    const sc = 0.62 + rand() * 1.05;
    d.position.set(x, y - 0.26 * sc, z);
    d.rotation.set(0, rand() * Math.PI * 2, 0);
    d.scale.setScalar(sc);
    d.updateMatrix();
    return true;
  }, true, 0);

  // Spawn GPU-driven toroidal wind-swept mesh grass (~49k blades, 1 draw call!) + Artisan SVG wildflowers!
  buildGPUMeadowAndFlowers(wildflowerTex);
}

// ============================================================================
// 9. Interactive Ride State, Handcar Physics & Camera Controls
// ============================================================================
const state = {
  started: false,
  paused: false,
  trackT: T_START,
  speed: 0,
  pumpPhase: 0,
  pumpEnergy: 0,
  wheelAngle: 0,
  railDistAcc: 0,
  pumpSfxCooldown: 0,
  bellTimer: 0,
  bellLoopCooldown: 0,
  camMode: 0,
  lookYaw: 0,
  lookPitch: 0,
  dragging: false,
  lastPointerX: 0,
  lastPointerY: 0,
  inspectorOn: false,
};

const keys = new Set();
let toastTimeout = null;
function showToast(msg, ms = 2600) {
  toastEl.textContent = msg;
  toastEl.classList.remove('hidden');
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => toastEl.classList.add('hidden'), ms);
}

let automatonGreetedThisVisit = false;

function ringBell(checkReactions = true) {
  state.bellTimer = 0.62;
  state.bellLoopCooldown = 0.40;
  audio.playBell(0.92, 0.985 + Math.random() * 0.03);

  if (checkReactions && handcarRoot) {
    // Only greet once per station visit (never spam hello on repeated bell rings!)
    if (handcarRoot.position.distanceTo(stationPos) < 30 && !automatonGreetedThisVisit) {
      triggerAutomatonWave();
    }
    // Intimate range for the Kitsune Fox reaction right beside the Hillside Torii Shrine
    if (foxRoot && handcarRoot.position.distanceTo(foxRoot.position) < 22) {
      foxHopTimer = 1.25;
      audio.playOneShot('fox_yip', 0.92, 0.96 + Math.random() * 0.08);
      showToast('Kitsune perks up at the Torii Shrine! ♪');
    }
  }
}

function triggerAutomatonWave() {
  if (automatonActions.wave && automatonState !== 'wave') {
    if (automatonActions.walk) automatonActions.walk.fadeOut(0.25);
    automatonActions.wave.reset().fadeIn(0.25).play();
    automatonState = 'wave';
  }
  if (automatonActions.wave) automatonActions.wave.timeScale = 1.05;
  if (!automatonGreetedThisVisit) {
    automatonGreetedThisVisit = true;
    audio.playVar('robot_hello', 3, 0.95);
    showToast('Stationmaster Automaton waves: "Ohayo! ♪"');
  }
}

function cycleCamera() {
  state.camMode = (state.camMode + 1) % CAMERA_MODES.length;
  state.lookYaw = 0;
  state.lookPitch = 0;
  labelCam.textContent = CAMERA_MODES[state.camMode];
}

function toggleInspector() {
  state.inspectorOn = !state.inspectorOn;
  inspectorPanel.classList.toggle('hidden', !state.inspectorOn);
  btnInspector.classList.toggle('active', state.inspectorOn);
  socketDebugGroup.visible = state.inspectorOn;
}

let settingsOpen = false;
function toggleSettings() {
  settingsOpen = !settingsOpen;
  settingsPanel.classList.toggle('hidden', !settingsOpen);
  btnSettings.classList.toggle('active', settingsOpen);
}

function resizePipeline() {
  const effDpr = Math.max(0.6, baseDpr * gfx.resScale);
  renderer.setPixelRatio(effDpr);
  renderer.setSize(window.innerWidth, window.innerHeight);

  const w = Math.max(1, Math.floor(window.innerWidth * effDpr));
  const h = Math.max(1, Math.floor(window.innerHeight * effDpr));
  rtScene.setSize(w, h);
  composer.setPixelRatio(effDpr);
  composer.setSize(window.innerWidth, window.innerHeight);
  bloomPass.setSize(window.innerWidth, window.innerHeight);

  ssaoGiPass.uniforms.uResolution.value.set(w, h);
  ssaoGiPass.uniforms.uInvProj.value.copy(camera.projectionMatrixInverse);
  ghibliFilmPass.uniforms.uResolution.value.set(window.innerWidth, window.innerHeight);
}

const optAgxEl   = document.getElementById('opt-agx');
const optSsaoEl  = document.getElementById('opt-ssao');
const optSsgiEl  = document.getElementById('opt-ssgi');
const optDofEl   = document.getElementById('opt-dof');
const optBloomEl = document.getElementById('opt-bloom');
const optResEl   = document.getElementById('opt-res');
const valResEl   = document.getElementById('val-res');
const optGrassEl = document.getElementById('opt-grass');
const valGrassEl = document.getElementById('val-grass');
const presetBtns = Array.from(document.querySelectorAll('.preset-btn'));

function syncSettingsUI() {
  optAgxEl.checked   = gfx.agx;
  optSsaoEl.checked  = gfx.ssao;
  optSsgiEl.checked  = gfx.ssgi;
  optDofEl.checked   = gfx.dof;
  optBloomEl.checked = gfx.bloom;
  optResEl.value     = Math.round(gfx.resScale * 100);
  valResEl.textContent = `${Math.round(gfx.resScale * 100)}%`;
  optGrassEl.value   = Math.round(gfx.grassRange * 100);
  valGrassEl.textContent = `${Math.round(gfx.grassRange * 100)}%`;
  for (const b of presetBtns) {
    b.classList.toggle('active', b.dataset.preset === gfx.preset);
  }
}

function applyGraphicsSettings(resizeNeeded = false) {
  renderer.toneMapping = gfx.agx ? THREE.AgXToneMapping : THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = gfx.agx ? 1.06 : 1.08;
  ssaoGiPass.uniforms.uSsaoOn.value   = gfx.ssao ? 1.0 : 0.0;
  ssaoGiPass.uniforms.uSsgiOn.value   = gfx.ssgi ? 1.0 : 0.0;
  ssaoGiPass.uniforms.uTapCount.value = gfx.ssaoTaps;
  bloomPass.enabled                   = gfx.bloom;
  ghibliFilmPass.uniforms.uDofOn.value = gfx.dof ? 1.0 : 0.0;
  meadowUniforms.uGrassRange.value    = gfx.grassRange;
  if (resizeNeeded) resizePipeline();
  syncSettingsUI();
}

function applyPreset(name) {
  gfx.preset = name;
  if (name === 'low') {
    gfx.agx = true; gfx.ssao = false; gfx.ssgi = false; gfx.dof = false; gfx.bloom = false;
    gfx.resScale = 0.70; gfx.grassRange = 0.50; gfx.ssaoTaps = 6;
  } else if (name === 'medium') {
    gfx.agx = true; gfx.ssao = true; gfx.ssgi = false; gfx.dof = true; gfx.bloom = true;
    gfx.resScale = 0.85; gfx.grassRange = 0.75; gfx.ssaoTaps = 8;
  } else {
    gfx.agx = true; gfx.ssao = true; gfx.ssgi = true; gfx.dof = true; gfx.bloom = true;
    gfx.resScale = 1.00; gfx.grassRange = 1.00; gfx.ssaoTaps = 12;
  }
  applyGraphicsSettings(true);
}

for (const b of presetBtns) {
  b.addEventListener('click', () => applyPreset(b.dataset.preset));
}
optAgxEl.addEventListener('change',   () => { gfx.preset = ''; gfx.agx   = optAgxEl.checked;   applyGraphicsSettings(false); });
optSsaoEl.addEventListener('change',  () => { gfx.preset = ''; gfx.ssao  = optSsaoEl.checked;  applyGraphicsSettings(false); });
optSsgiEl.addEventListener('change',  () => { gfx.preset = ''; gfx.ssgi  = optSsgiEl.checked;  applyGraphicsSettings(false); });
optDofEl.addEventListener('change',   () => { gfx.preset = ''; gfx.dof   = optDofEl.checked;   applyGraphicsSettings(false); });
optBloomEl.addEventListener('change', () => { gfx.preset = ''; gfx.bloom = optBloomEl.checked; applyGraphicsSettings(false); });
optResEl.addEventListener('input',    () => { gfx.preset = ''; gfx.resScale = Number(optResEl.value) / 100; applyGraphicsSettings(true); });
optGrassEl.addEventListener('input',  () => { gfx.preset = ''; gfx.grassRange = Number(optGrassEl.value) / 100; applyGraphicsSettings(false); });

function setPaused(p) {
  state.paused = p;
  pauseOverlay.classList.toggle('hidden', !p);
}

window.addEventListener('keydown', (e) => {
  if (!state.started) {
    if (e.code === 'Space' || e.code === 'Enter') startRide();
    return;
  }
  if (e.code === 'Escape' || e.code === 'KeyM') {
    setPaused(!state.paused);
    return;
  }
  if (state.paused) return;
  keys.add(e.code);
  if ((e.code === 'Space' || e.code === 'KeyB') && !e.repeat) {
    e.preventDefault();
    ringBell(true);
  }
  if (e.code === 'Space') e.preventDefault();
  if (e.code === 'KeyC' && !e.repeat) cycleCamera();
  if ((e.code === 'Tab' || e.code === 'KeyI') && !e.repeat) { e.preventDefault(); toggleInspector(); }
  if (e.code === 'KeyG' && !e.repeat) toggleSettings();
  if (e.code === 'Digit1') { state.trackT = T_START; state.speed = 0; camInit = false; }
  if (e.code === 'Digit2') { state.trackT = T_BRIDGE_0 + (T_BRIDGE_1 - T_BRIDGE_0) * 0.16; state.speed = 0; camInit = false; }
  if (e.code === 'Digit3') { state.trackT = (T_SHRINE - 0.045 + 1) % 1; state.speed = 0; camInit = false; }
  if (e.code === 'Digit4') { state.trackT = (T_CROSSING - 0.055 + 1) % 1; state.speed = 0; camInit = false; }
});
window.addEventListener('keyup', (e) => keys.delete(e.code));

canvas.addEventListener('pointerdown', (e) => {
  state.dragging = true;
  state.lastPointerX = e.clientX;
  state.lastPointerY = e.clientY;
});
window.addEventListener('pointerup', () => { state.dragging = false; });
window.addEventListener('pointermove', (e) => {
  if (!state.dragging || !state.started || state.paused) return;
  const dx = e.clientX - state.lastPointerX;
  const dy = e.clientY - state.lastPointerY;
  state.lastPointerX = e.clientX;
  state.lastPointerY = e.clientY;
  state.lookYaw -= dx * 0.005;
  state.lookPitch = Math.max(-0.45, Math.min(0.65, state.lookPitch - dy * 0.004));
});

async function startRide() {
  await audio.start();
  state.started = true;
  startOverlay.classList.add('hidden');
  hud.classList.remove('hidden');
  setTimeout(() => ringBell(), 320);
}

document.getElementById('btn-ride').addEventListener('click', startRide);
document.getElementById('btn-cam').addEventListener('click', cycleCamera);
document.getElementById('btn-bell').addEventListener('click', ringBell);
btnInspector.addEventListener('click', toggleInspector);
btnSettings.addEventListener('click', toggleSettings);
document.getElementById('btn-menu').addEventListener('click', () => setPaused(true));
document.getElementById('btn-resume').addEventListener('click', () => setPaused(false));
document.getElementById('btn-reset').addEventListener('click', () => {
  state.trackT = T_START;
  state.speed = 0;
  camInit = false;
  setPaused(false);
});

const bindSlider = (id, valId, ch) => {
  const el = document.getElementById(id);
  const vEl = document.getElementById(valId);
  el.addEventListener('input', () => {
    vEl.textContent = `${el.value}%`;
    audio.setVolume(ch, Number(el.value) / 100);
  });
};
bindSlider('vol-music', 'val-music', 'music');
bindSlider('vol-ambience', 'val-ambience', 'ambience');
bindSlider('vol-sfx', 'val-sfx', 'sfx');

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  resizePipeline();
});

function updateLandmarkHUD(hcPos) {
  const dStation  = hcPos.distanceTo(stationPos);
  const dBridge   = hcPos.distanceTo(bridgeCenterPos);
  const dShrine   = hcPos.distanceTo(shrinePos);
  const dCrossing = hcPos.distanceTo(crossingPos);

  if (dStation < 28) {
    landmarkNameEl.textContent = 'Natsuyama Station · なつやま';
    landmarkDetailEl.textContent = 'Mossy .tex platform, SVG signboard & waving 16-bone IK Automaton';
  } else if (dBridge < 38) {
    landmarkNameEl.textContent = 'Curved Mossy Stone Viaduct';
    landmarkDetailEl.textContent = 'Spline-conformed CSG stone arches spanning the turquoise mountain river';
  } else if (dShrine < 34) {
    landmarkNameEl.textContent = 'Hillside Torii Shrine & Kitsune';
    landmarkDetailEl.textContent = 'Curved vermilion torii gate, stone lanterns & SDF Red Fox (ring bell!)';
  } else if (dCrossing < 28) {
    landmarkNameEl.textContent = 'Meadow Crossing & Farmhouse';
    landmarkDetailEl.textContent = 'SVG crossbuck decal, animated barrier nodes & fumikiri chime';
  } else {
    landmarkNameEl.textContent = 'Brick Embankment & Summer Ridge';
    landmarkDetailEl.textContent = 'Curved .tex brick walls, stochastic gravel ballast & windswept meadows';
  }
}

// ============================================================================
// 10. Main Animation Loop
// ============================================================================
const clock = new THREE.Clock();
const camPosSmooth = new THREE.Vector3();
const camLookSmooth = new THREE.Vector3();
let camInit = false;

const MAX_SPEED_MPS = 25.0 / 3.6; // Cozy 25.0 km/h max handcar cruising speed!
const MAX_REV_MPS   = -12.0 / 3.6; // Smooth 12.0 km/h reverse pumping speed!
const camFwdVec = new THREE.Vector3();
let fpsFrames = 0;
let fpsLastTime = performance.now();
let fpsDisplay = 60;

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, clock.getDelta());
  const elapsed = clock.elapsedTime;

  // Accurate rolling framerate counter for the Inspector (unclamped wall clock!)
  fpsFrames++;
  const nowPerf = performance.now();
  if (nowPerf - fpsLastTime >= 300) {
    fpsDisplay = Math.round((fpsFrames * 1000) / (nowPerf - fpsLastTime));
    fpsFrames = 0;
    fpsLastTime = nowPerf;
  }

  skyUniforms.uTime.value = elapsed;
  waterUniforms.uTime.value = elapsed;
  windUniforms.uTime.value = elapsed;

  if (handcarRoot && !state.paused) {
    const pumpingFwd = state.started && (keys.has('KeyW') || keys.has('ArrowUp'));
    const pumpingRev = state.started && (keys.has('KeyS') || keys.has('ArrowDown'));
    const lookL = state.started && (keys.has('KeyA') || keys.has('ArrowLeft'));
    const lookR = state.started && (keys.has('KeyD') || keys.has('ArrowRight'));
    if (lookL) state.lookYaw += dt * 1.15;
    if (lookR) state.lookYaw -= dt * 1.15;

    if (pumpingFwd) {
      state.speed = Math.min(MAX_SPEED_MPS, state.speed + 4.6 * dt);
    } else if (pumpingRev) {
      // Smooth braking into reverse pumping (both forward & backward pump!)
      const decel = state.speed > 0 ? 7.8 : 4.2;
      state.speed = Math.max(MAX_REV_MPS, state.speed - decel * dt);
    } else if (state.started) {
      // Satisfying smooth steel-on-steel coasting!
      state.speed *= Math.pow(0.84, dt);
      if (Math.abs(state.speed) < 0.04) state.speed = 0;
    }

    const ds = state.speed * dt;
    state.trackT = (state.trackT + ds / TRACK_LENGTH + 1) % 1;
    const frame = getTrackFrame(state.trackT);
    const yaw = Math.atan2(frame.tan.x, frame.tan.z);

    const railBob = Math.sin(elapsed * 14.0) * Math.min(1, Math.abs(state.speed) / MAX_SPEED_MPS) * 0.008;
    handcarRoot.position.set(frame.pos.x, frame.pos.y + 0.095 + railBob, frame.pos.z);
    handcarRoot.rotation.set(0, yaw, 0);

    state.wheelAngle += ds / WHEEL_RADIUS;
    for (const w of handcarNodes.wheels) w.rotation.x = state.wheelAngle;

    // True Fixed-Gear Dressin Mechanics (NO freewheeling! Linked 1:1 to signed rail velocity forward & backward!)
    const prevSin = Math.sin(state.pumpPhase);
    state.pumpPhase += ds * 1.45; // Direct mechanical gear ratio to rail travel distance
    const curSin = Math.sin(state.pumpPhase);
    const curCos = Math.cos(state.pumpPhase);

    // Exact 2-bar crank-rocker linkage kinematics connecting flywheel pin <-> connecting rod <-> seesaw lever!
    const crankR = 0.09;
    const pinZ = 0.20;
    const leverAngle = -Math.asin(Math.max(-0.92, Math.min(0.92, (crankR * curCos) / pinZ)));
    if (handcarNodes.pumpCrank) {
      handcarNodes.pumpCrank.rotation.x = state.pumpPhase;
    }
    if (handcarNodes.pump) {
      handcarNodes.pump.rotation.x = leverAngle;
    }
    if (handcarNodes.pumpRod) {
      const yTop = 1.375 - pinZ * Math.sin(leverAngle);
      const zTop = pinZ * Math.cos(leverAngle);
      const yCrank = 0.82 + crankR * curCos;
      const zCrank = 0.20 + crankR * curSin;
      const dy = yCrank - yTop;
      const dz = zCrank - zTop;
      const rodLen = Math.hypot(dy, dz);
      // Aim connecting rod directly at the orbiting crank pin so both joints stay 100% locked!
      handcarNodes.pumpRod.rotation.x = -Math.atan2(dz, -dy) - leverAngle;
      handcarNodes.pumpRod.scale.y = rodLen / 0.555;
    }

    state.pumpSfxCooldown = Math.max(0, state.pumpSfxCooldown - dt);
    const crossedStroke = (prevSin < 0 && curSin >= 0) || (prevSin > 0 && curSin <= 0);
    const spdNorm = Math.min(1, Math.abs(state.speed) / MAX_SPEED_MPS);
    if (Math.abs(state.speed) > 0.55 && crossedStroke && state.pumpSfxCooldown <= 0) {
      audio.playVar('pump_creak', 3, 0.18 + 0.24 * spdNorm, 0.92 + spdNorm * 0.14);
      state.pumpSfxCooldown = 0.34;
    }

    state.railDistAcc += Math.abs(ds);
    if (state.railDistAcc >= 8.5) {
      state.railDistAcc -= 8.5;
      const spdFactor = Math.min(1, Math.abs(state.speed) / MAX_SPEED_MPS);
      audio.playVar('rail_clack', 4, 0.24 + spdFactor * 0.42, 0.92 + spdFactor * 0.16);
    }

    // Clean rhythmic brass bell hold-loop (never layers OS key-repeat!)
    state.bellLoopCooldown = Math.max(0, state.bellLoopCooldown - dt);
    if (state.started && (keys.has('Space') || keys.has('KeyB')) && state.bellLoopCooldown <= 0) {
      ringBell(false);
    }
    if (state.bellTimer > 0) {
      state.bellTimer = Math.max(0, state.bellTimer - dt);
      if (handcarNodes.bell) handcarNodes.bell.rotation.z = Math.sin(state.bellTimer * 26.0) * 0.42 * (state.bellTimer / 0.62);
    } else if (handcarNodes.bell) {
      handcarNodes.bell.rotation.z *= 0.85;
    }

    // Stationmaster Automaton IK reactivity
    automatonGreetCooldown = Math.max(0, automatonGreetCooldown - dt);
    if (automatonRoot && automatonMixer) {
      automatonMixer.update(dt);
      const distToAuto = handcarRoot.position.distanceTo(automatonRoot.position);
      if (distToAuto < 38) {
        const desiredYaw = Math.atan2(
          handcarRoot.position.x - automatonRoot.position.x,
          handcarRoot.position.z - automatonRoot.position.z
        );
        let diff = desiredYaw - automatonRoot.rotation.y;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        automatonRoot.rotation.y += diff * Math.min(1, dt * 3.5);

        if (automatonState !== 'wave' && automatonActions.wave) {
          if (automatonActions.walk) automatonActions.walk.fadeOut(0.25);
          automatonActions.wave.reset().fadeIn(0.25).play();
          automatonState = 'wave';
        }
        if (automatonActions.wave) automatonActions.wave.timeScale = distToAuto < 22 ? 1.05 : 0.72;
        if (distToAuto < 20 && state.started && !automatonGreetedThisVisit) triggerAutomatonWave();
      } else {
        if (distToAuto > 45) automatonGreetedThisVisit = false;
        if (automatonActions.walk && automatonState !== 'walk') {
          if (automatonActions.wave) automatonActions.wave.fadeOut(0.35);
          automatonActions.walk.reset().fadeIn(0.35).play();
          automatonActions.walk.timeScale = 0.65;
          automatonState = 'walk';
        }
      }
    }

    // Articulated Kitsune Fox: turns & tilts head curiously to watch the player go by,
    // gently swishes tail, and hops cleanly atop its grounded mossy stone when bell rings!
    if (foxRoot) {
      const distFox = handcarRoot.position.distanceTo(foxRoot.position);
      if (foxHeadNode) {
        let targetHeadYaw = Math.sin(elapsed * 0.55) * 0.16;
        let targetHeadPitch = 0.0;
        let targetHeadRoll = Math.sin(elapsed * 0.85) * 0.04;
        if (distFox < 38) {
          const dx = handcarRoot.position.x - foxRoot.position.x;
          const dz = handcarRoot.position.z - foxRoot.position.z;
          const worldYaw = Math.atan2(dx, dz);
          let relYaw = worldYaw - foxRoot.rotation.y;
          while (relYaw > Math.PI) relYaw -= Math.PI * 2;
          while (relYaw < -Math.PI) relYaw += Math.PI * 2;
          targetHeadYaw = Math.max(-1.18, Math.min(1.18, relYaw));
          const dy = (handcarRoot.position.y + 1.2) - (foxRoot.position.y + 1.35);
          targetHeadPitch = Math.max(-0.28, Math.min(0.28, -Math.atan2(dy, Math.max(2.0, distFox))));
          // Curious little head tilt when watching the passing dressin!
          targetHeadRoll = Math.max(-0.18, Math.min(0.18, -targetHeadYaw * 0.14)) + (foxHopTimer > 0 ? Math.sin(foxHopTimer * 14.0) * 0.14 : 0);
        }
        const headLerp = Math.min(1, dt * 5.2);
        foxHeadNode.rotation.y += (targetHeadYaw - foxHeadNode.rotation.y) * headLerp;
        foxHeadNode.rotation.x += (targetHeadPitch - foxHeadNode.rotation.x) * headLerp;
        foxHeadNode.rotation.z += (targetHeadRoll - foxHeadNode.rotation.z) * headLerp;
      }

      if (foxTailNode) {
        const wagFreq = foxHopTimer > 0 ? 15.0 : 2.1;
        const wagAmp  = foxHopTimer > 0 ? 0.28 : 0.07;
        foxTailNode.rotation.y = Math.sin(elapsed * wagFreq) * wagAmp;
      }

      if (foxBodyNode) {
        if (foxHopTimer > 0) {
          foxHopTimer = Math.max(0, foxHopTimer - dt);
          foxBodyNode.position.y = foxBodyBaseY + Math.abs(Math.sin(foxHopTimer * Math.PI * 3.2)) * 0.34 * (foxHopTimer / 1.25);
        } else {
          foxBodyNode.position.y = foxBodyBaseY;
        }
      }
    }

    // Railroad crossing barriers & flashing red lights
    const distCrossing = handcarRoot.position.distanceTo(crossingPos);
    const crossingActive = distCrossing < 34;
    const targetArmAngle = crossingActive ? 0.02 : 1.38;
    for (const arm of crossingBarriers) arm.rotation.z += (targetArmAngle - arm.rotation.z) * Math.min(1, dt * 2.8);
    for (const cl of crossingLights) {
      cl.light.intensity = crossingActive ? (Math.sin(elapsed * 7.8 + cl.phase) > 0 ? 6.0 : 0.15) : 0.0;
    }

    const distRiver = handcarRoot.position.distanceTo(bridgeCenterPos);
    camera.getWorldDirection(camFwdVec);
    audio.updateSpatial(
      Math.max(0, 1 - distRiver / 55),
      Math.max(0, 1 - distCrossing / 34),
      camera.position,
      camFwdVec,
      camera.up
    );
    updateLandmarkHUD(handcarRoot.position);

    speedValEl.textContent = Math.abs(state.speed * 3.6).toFixed(1);
    pumpFillEl.style.width = `${Math.round(Math.min(100, (Math.abs(state.speed) / MAX_SPEED_MPS) * 100))}%`;

    // Camera Framing
    const desiredPos = new THREE.Vector3();
    const desiredLook = new THREE.Vector3();

    if (!state.started) {
      const sway = Math.sin(elapsed * 0.35) * 0.65;
      desiredPos.copy(handcarRoot.position)
        .addScaledVector(frame.tan, -6.5)
        .addScaledVector(frame.right, 1.45 + sway * 0.4)
        .add(new THREE.Vector3(0, 2.65 + Math.sin(elapsed * 0.25) * 0.12, 0));
      desiredLook.copy(handcarRoot.position)
        .addScaledVector(frame.tan, 18.0)
        .addScaledVector(frame.right, -1.6)
        .add(new THREE.Vector3(0, 4.4, 0));
    } else if (state.camMode === 0) {
      const yawTotal = yaw + state.lookYaw;
      const dist = 6.2;
      desiredPos.set(
        handcarRoot.position.x - Math.sin(yawTotal) * dist,
        handcarRoot.position.y + 2.65 + state.lookPitch * 2.2,
        handcarRoot.position.z - Math.cos(yawTotal) * dist
      );
      desiredLook.set(
        handcarRoot.position.x + Math.sin(yawTotal) * 11.5,
        handcarRoot.position.y + 1.85 - state.lookPitch * 2.5,
        handcarRoot.position.z + Math.cos(yawTotal) * 11.5
      );
    } else if (state.camMode === 1) {
      handcarRoot.updateMatrixWorld(true);
      if (handcarNodes.camRider) handcarNodes.camRider.getWorldPosition(desiredPos);
      else desiredPos.copy(handcarRoot.position).add(new THREE.Vector3(0, 2.28, 0));
      const yawTotal = yaw + state.lookYaw;
      desiredLook.set(
        desiredPos.x + Math.sin(yawTotal) * 14.0,
        desiredPos.y - 0.15 - state.lookPitch * 6.0,
        desiredPos.z + Math.cos(yawTotal) * 14.0
      );
    } else if (state.camMode === 2) {
      // Side Scenic Camera positioned on the scenic inner/river side looking across the curved viaduct!
      desiredPos.copy(handcarRoot.position)
        .addScaledVector(frame.right, -9.5)
        .addScaledVector(frame.tan, 4.5)
        .add(new THREE.Vector3(0, 1.4, 0));
      desiredLook.copy(handcarRoot.position)
        .addScaledVector(frame.tan, 3.0)
        .add(new THREE.Vector3(0, 0.8, 0));
    } else {
      const ang = elapsed * 0.22 + state.lookYaw;
      desiredPos.set(
        handcarRoot.position.x + Math.cos(ang) * 18,
        handcarRoot.position.y + 9.5 + state.lookPitch * 6,
        handcarRoot.position.z + Math.sin(ang) * 18
      );
      desiredLook.copy(handcarRoot.position).add(new THREE.Vector3(0, 1.6, 0));
    }

    if (!camInit) {
      camPosSmooth.copy(desiredPos);
      camLookSmooth.copy(desiredLook);
      camInit = true;
    } else {
      const camLerp = state.camMode === 1 ? Math.min(1, dt * 18) : Math.min(1, dt * 6.5);
      camPosSmooth.lerp(desiredPos, camLerp);
      camLookSmooth.lerp(desiredLook, camLerp);
    }
    camera.position.copy(camPosSmooth);
    camera.lookAt(camLookSmooth);
    meadowUniforms.uCameraXZ.value.set(camera.position.x, camera.position.z);
  }

  renderer.info.reset();
  composer.render();

  if (state.inspectorOn) {
    statFpsEl.textContent = fpsDisplay;
    statDrawsEl.textContent = renderer.info.render.calls;
    statTrisEl.textContent = `${(renderer.info.render.triangles / 1000).toFixed(1)}k`;
    statLodsEl.textContent = `${foliageTreeCount}`;
    statSocketsEl.textContent = totalSocketCount;
  }
}

// ============================================================================
// 11. Boot Sequence
// ============================================================================
async function boot() {
  const glbList = [
    ['handcar',            'assets/handcar.glb'],
    ['natsuyama_station',  'assets/natsuyama_station.glb'],
    ['clockwork_automaton','assets/clockwork_automaton.glb'],
    ['stone_viaduct_arch', 'assets/stone_viaduct_arch.glb'],
    ['bridge_abutment',    'assets/bridge_abutment.glb'],
    ['brick_wall_seg',     'assets/brick_wall_seg.glb'],
    ['telegraph_pole',     'assets/telegraph_pole.glb'],
    ['rail_sleeper',       'assets/rail_sleeper.glb'],
    ['torii_shrine',       'assets/torii_shrine.glb'],
    ['shrine_fox',         'assets/shrine_fox.glb'],
    ['rail_crossing',      'assets/rail_crossing.glb'],
    ['farmhouse',          'assets/farmhouse.glb'],
    ['tree_trunk_broad',   'assets/tree_trunk_broad.glb'],
    ['tree_trunk_cypress', 'assets/tree_trunk_cypress.glb'],
    ['meadow_rock',        'assets/meadow_rock.glb'],
  ];

  const texList = {
    grassBase:   { url: 'assets/tex_grass_basecolor.png',   srgb: true },
    grassNrm:    { url: 'assets/tex_grass_normal.png',      srgb: false },
    ballastBase: { url: 'assets/tex_ballast_basecolor.png', srgb: true },
    ballastNrm:  { url: 'assets/tex_ballast_normal.png',    srgb: false },
    rockBase:    { url: 'assets/tex_rock_basecolor.png',    srgb: true },
    rockNrm:     { url: 'assets/tex_rock_normal.png',       srgb: false },
    leafCluster: { url: 'assets/tex_leaf_cluster.png',      srgb: true },
    cypressBough:{ url: 'assets/tex_cypress_bough.png',     srgb: true },
    wildflowers: { url: 'assets/tex_wildflowers.png',       srgb: true },
  };

  const audioFiles = {
    countryside_music: 'assets/countryside_music.wav',
    summer_ambience:   'assets/summer_ambience.wav',
    river_loop:        'assets/river_loop.wav',
    cicadas_loop:      'assets/cicadas_loop.wav',
    crossing_ding:     'assets/crossing_ding.wav',
    handcar_bell:      'assets/handcar_bell.wav',
    fox_yip:           'assets/fox_yip.wav',
    rail_clack_01:     'assets/rail_clack_01.wav',
    rail_clack_02:     'assets/rail_clack_02.wav',
    rail_clack_03:     'assets/rail_clack_03.wav',
    rail_clack_04:     'assets/rail_clack_04.wav',
    pump_creak_01:     'assets/pump_creak_01.wav',
    pump_creak_02:     'assets/pump_creak_02.wav',
    pump_creak_03:     'assets/pump_creak_03.wav',
    robot_hello_01:    'assets/robot_hello_01.wav',
    robot_hello_02:    'assets/robot_hello_02.wav',
    robot_hello_03:    'assets/robot_hello_03.wav',
  };

  const totalSteps = glbList.length + Object.keys(texList).length + Object.keys(audioFiles).length + 1;
  let done = 0;
  const bump = (msg) => {
    done++;
    loadingBar.style.width = `${Math.round((done / totalSteps) * 100)}%`;
    if (msg) loadingText.textContent = msg;
  };

  await loadRawHeightmap('assets/natsuyama_valley_height16.png');
  bump('Loaded Artisan 16-bit mountain heightmap…');

  const loadedTextures = {};
  await Promise.all([
    ...glbList.map(async ([key, url]) => {
      const gltf = await gltfLoader.loadAsync(url);
      models.set(key, gltf);
      bump(`Loaded ${key.replace(/_/g, ' ')}…`);
    }),
    ...Object.entries(texList).map(async ([key, info]) => {
      const tex = await texLoader.loadAsync(info.url);
      if (info.srgb) tex.colorSpace = THREE.SRGBColorSpace;
      loadedTextures[key] = tex;
      bump(`Loaded PBR landscape texture…`);
    }),
  ]);

  await audio.loadAll(audioFiles, () => bump('Loaded solo piano & summer ambience…'));

  buildStochasticLandscape(loadedTextures);
  buildRailwayTracks();
  buildLandmarksAndProps();
  buildLushFoliage(loadedTextures.leafCluster, loadedTextures.cypressBough, loadedTextures.wildflowers);

  loadingScreen.classList.add('hidden');
  startOverlay.classList.remove('hidden');
  animate();
}

boot().catch((err) => {
  console.error(err);
  loadingText.textContent = `Error loading demo: ${err.message}`;
});
