<div align="center">

# 🪔 Virtual Tamil Kuthu Vilakku — 3D Inaugural Lamp Lighting Ceremony

**An interactive 3D WebGL inaugural ceremony for Tamil cultural events (*Vizha*), college fests, weddings, temple functions, and corporate launches.**

[![Three.js](https://img.shields.io/badge/Three.js-0.172.0-000000?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![Vite](https://img.shields.io/badge/Vite-6.x-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)
[![Blender](https://img.shields.io/badge/Blender-5.3_LTS-F5792A?style=for-the-badge&logo=blender&logoColor=white)](https://www.blender.org/)
[![Draco](https://img.shields.io/badge/glTF_Draco-Compressed-22B573?style=for-the-badge)](https://google.github.io/draco/)
[![WebGL](https://img.shields.io/badge/WebGL2-ACES_Filmic_%2B_Bloom-D4891E?style=for-the-badge&logo=webgl&logoColor=white)](https://www.khronos.org/webgl/)
[![Vercel](https://img.shields.io/badge/Deploy-Vercel_Ready-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://vercel.com/)

✨ *Step into a warmly lit Dravidian stone temple mandapam where a traditional Host welcomes guests, picks up a sacred beeswax candle from a floral-adorned brass stand, and invites you to illuminate all five directional **thiri** wicks of the Peacock Kuthu Vilakku before Lord Vinayagar.* 🙏

</div>

---

## ✨ Key Ceremonial Highlights

- 🏛️ **360° Dravidian Temple Mandapam:** Sculpted stone pillars, cascading marigold and *malligai* garlands with GPU wind sway, swirling sanctum golden Chakra (`TH_Sanctum_Golden_Mandala`), planar granite reflection sheen, and traditional crimson-ochre & ivory *Poo Kolam*.
- 👩🏽‍🌾 **Lifelike Kanjeevaram Saree Host:** Rigged hero character with thick layered hair, side-draped *malligai poo*, temple jewelry, lip-sync morph targets, smooth bend-down pickup kinematics, and natural 90°-elbow candle offering posture.
- 🪔 **Peacock *Kuthu Vilakku* Craftsmanship:** 5-spout brass oil lamp featuring helically twisted 2-ply cotton *thiri* wicks soaking in a shimmering golden sesame oil reservoir (`KV_OilPool`).
- 🕯️ **True Interactive Lighting & Pullback:** Guide the candle flame manually across all five spouts; after each ignition, the candle pulls smoothly back from the rim while the *Kuthu Vilakku* swirls the next unlit direction toward you.
- 🔔 **Procedural Temple Soundscape & Voice:** Synthesized Web Audio temple bells, pentatonic ignition chimes, warm flame whoosh, and Web Speech API (`en-IN`) voice guidance.
- ⚡ **Pre-Compiled Fast Boot:** Shared singleton Draco WASM decoder, pre-compiled WebGL shaders (`renderer.compileAsync`), auspicious preloader curtain, and persistent **Krish CS** credits watermark.

---

## 🧭 Ceremonial Choreography Flow

```mermaid
flowchart LR
    L["⏳ Loader<br/>Welcome to the Inauguration"] --> W["🙏 WELCOME<br/>Host Greeting + Bell"]
    W --> F["🚶‍♀️ FETCH_CANDLE<br/>Bend & Pick Up Candle"]
    F --> A["🕯️ APPROACH<br/>Carry Candle Forward"]
    A --> O["🤲 OFFER_CANDLE<br/>Grab the Candle"]
    O --> I["🔥 LIGHT_LAMP<br/>5 Spouts + Pullback + Swirl"]
    I --> C["✨ CELEBRATION<br/>360° Orbit & Finale"]
```

---

## 📊 Ceremony Phases & Interactions

| Phase | State Key | Camera & Choreography | Sound & Visuals |
| :--- | :--- | :--- | :--- |
| **⏳ Preloader** | `PRE_START` | Loads compressed GLBs in parallel via shared Draco worker & compiles shaders | *"Welcome to the Inauguration — Inauguration is beginning…"* + Progress bar |
| **🙏 Welcome** | `WELCOME` | Warm frontal framing of Host beside the *Kuthu Vilakku* & Sanctum | Temple bell (`528 Hz`) + spoken greeting synced to facial visemes |
| **🌺 Fetch Candle** | `FETCH_CANDLE` | Host walks to the 24K brass `Padma Peetha` stand & bends down gracefully | Smooth hip/knee flexion + candle pickup chime |
| **🚶‍♀️ Approach** | `APPROACH` | Host turns & carries the lit beeswax candle cleanly toward center | Steady bent-arm carry posture |
| **🕯️ Offer Candle** | `OFFER_CANDLE` | 3/4 portrait showing straight upper arm & natural ~90° bent forearm offer | `Grab the Candle` button, direct candle tap, or `Enter` / `Space` |
| **🔥 Light Lamp** | `LIGHT_LAMP` | Centered overhead bowl view; candle pulls back cleanly after wicks 1–4 ignite | Auto-swirling *Kuthu Vilakku* + pentatonic ignition chimes & spark bursts |
| **✨ Celebration** | `CELEBRATION` | Smooth cubic zoom-out revealing all 5 lit flames, *Poo Kolam* & swirling Chakra | Grand finale harmonic bells + full `OrbitControls` exploration |

---

## 🛠️ Tech Stack

| Layer | Technologies & APIs | Purpose |
| :--- | :--- | :--- |
| **🌐 Frontend Core** | HTML5, Modern CSS3 (`Cinzel`, `Plus Jakarta Sans`), ES Modules | Semantic HUD, preloader (`<progress>`), reduced-motion & forced-colors support |
| **⚡ Bundler** | Vite 6 (`^6.0.0`) + Custom Virtual Asset Plugin | Chunk splitting (`vendor-three`), instant HMR, automatic brand logo detection |
| **🎮 3D Graphics** | Three.js (`^0.172.0`) — WebGL2, `ACESFilmicToneMapping`, `InstancedMesh` | Physically based temple, brass, oil, cotton wick, skin & silk rendering |
| **✨ Post-Processing** | `EffectComposer`, `RenderPass`, `UnrealBloomPass`, `OutputPass`, `Reflector` | Warm flame halation bloom, planar granite reflections, custom GLSL shaders |
| **🗜️ Asset Pipeline** | Blender 5.3 LTS (`bpy` & `bmesh`), Draco WASM, WebP Textures | Procedural sculpting, Rigify skinning, morph targets & geometry compression |
| **🔊 Audio & Voice** | Web Audio API + Web Speech API (`SpeechSynthesis`) | Procedural harmonics, noise-filtered flame whoosh & syllable lip-sync |
| **☁️ Hosting** | Vercel (`vercel.json` & `.vercelignore`) | Global CDN delivery with long-lived `/draco/*` & `/models/*` cache headers |

---

## 🎮 Interactive Controls

| Stage | Mouse / Trackpad | Touch | Keyboard |
| :--- | :--- | :--- | :--- |
| **Welcome Gate** | Click **Begin Inaugural Ceremony** | Tap **Begin Inaugural Ceremony** | `Tab` + `Enter` / `Space` |
| **Candle Offering** | Click candle in 3D or **Grab the Candle** | Tap candle or **Grab the Candle** | `Enter` or `Space` |
| **Lamp Lighting** | Move cursor over each of the 5 spouts | Touch & drag flame toward each spout | `W` `A` `S` `D` or `↑` `←` `↓` `→` |
| **Finale View** | Drag to orbit 360°, scroll to zoom | One-finger orbit, pinch to zoom | Top toolbar **Sound On/Off** & **Restart** |

---

## 📦 Asset Optimization Footprint

All runtime `.glb` models are exported with Draco mesh compression and WebP textures, decoded through a single preloaded `/draco/` WASM worker pool:

| Asset File | Role | Draco + WebP Size | Before Compression |
| :--- | :--- | :--- | :--- |
| `public/models/kuthu_vilakku_blender.glb` | Peacock *Kuthu Vilakku*, sesame oil pool & 2-ply *thiri* wicks | **0.41 MB** | ~6.4 MB |
| `public/models/saree_host_blender.glb` | Saree Host, jasmine garlands, jewelry & 72 viseme morph targets | **5.71 MB** | ~37.5 MB |
| `public/models/temple_hall_blender.glb` | Dravidian temple mandapam, Lord Vinayagar, garlands & side lamps | **2.66 MB** | ~34.6 MB |
| **Total Initial Payload** | **Combined 3D Ceremony Scene** | **8.78 MB** | **~78.5 MB (~89% smaller)** |

---

## 📂 Repository Structure

```text
├── index.html                        # Stage markup, preload hints, loader curtain & Krish CS watermark
├── package.json                      # Dependencies & npm scripts
├── vite.config.js                    # Manual vendor-three chunking & virtual:krish-logo resolver
├── vercel.json                       # Vercel build & CDN cache headers
├── .vercelignore                     # Excludes authoring sources & screenshots from deployment
├── public/
│   ├── assets/
│   │   └── logo/                     # 👈 Drop your Krish CS logo image here (png/webp/svg/jpg)
│   ├── draco/                        # Self-hosted Draco WASM decoder
│   └── models/                       # Compressed runtime .glb assets
├── src/
│   ├── main.js                       # Phase state machine, preloader, pullback & camera choreography
│   ├── style.css                     # Crimson & antique gold theme, spinner & bottom watermark
│   ├── audio/
│   │   └── ceremonyAudio.js          # Web Audio bell/flame synthesizer & SpeechSynthesis viseme driver
│   └── scene/
│       ├── gltfLoader.js             # Shared singleton GLTFLoader + preloaded DRACOLoader pool
│       ├── candleAndFlame.js         # Beeswax candle + multi-zone GLSL flame shaders & glow halos
│       ├── characterAnimator.js      # Skeletal IK, straight-to-bent candle offer & bend-down pickup
│       ├── inauguralHall.js          # Temple hall loader, Chakra swirl, Poo Kolam, stand & god-rays
│       ├── kuthuVilakku.js           # 5-spout flame anchors, spark bursts & oil/wick PBR tuning
│       └── sareeSystem.js            # Host loader & anisotropy-safe PBR conditioning
└── blender/
    ├── hero_pipeline/                # Cycles/Rigify studio pipelines for Host, Vinayagar & Master
    └── modules/                      # Modular bpy sculptors (Peacock lamp, Saree, Hair, Jewelry)
```

---

## 🎨 Adding Your Custom Krish CS Logo

An empty image folder is already wired for your brand mark:

1. Place your logo file (e.g., `krish-cs.png`, `logo.webp`, or `logo.svg`) inside **`public/assets/logo/`**.
2. `vite.config.js` (`virtual:krish-logo`) automatically detects the image at dev/build time and swaps it seamlessly into both the **Welcome Loading Curtain** and the persistent **Bottom Watermark**.

---

## 🚀 Local Development & Deployment

### Prerequisites
- **Node.js** `>= 18` and **npm**
- *(Optional, only to re-bake `.glb` assets from Python scripts)* **Blender 5.3 LTS**

### Run Locally
```bash
npm install
npm run dev
```

### Build & Preview Production Bundle
```bash
npm run build
npm run preview
```

### Deploy to Vercel
```bash
npx vercel --prod
```

---

<div align="center">

**Made with ❤️ by Krish CS**

</div>
