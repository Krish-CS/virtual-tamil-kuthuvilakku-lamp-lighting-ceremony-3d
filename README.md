# Virtual Tamil Kuthu Vilakku — 3D Inaugural Lamp Lighting Ceremony

An interactive 3D WebGL inaugural ceremony application built with **Three.js**, **Vite**, and **Blender 5.3 LTS**, designed for Tamil cultural functions, college fests, corporate launches, temple inaugurations, weddings, and auspicious gatherings (*Vizha*).

Step into a warmly lit Dravidian stone temple mandapam where a traditional Host welcomes guests, lifts a lit beeswax candle from a floral-adorned brass stand, and invites the chief guest to personally illuminate all five directional *thiri* wicks of the **Peacock Kuthu Vilakku** before Lord Vinayagar.

---

## Ceremonial Flow & Interactive Features

1. **Auspicious Welcome (`WELCOME`)** — The Host greets the guest with synthesized temple bell harmonics and Web Speech API dialogue synchronized to facial morph-target lip-sync visemes.
2. **Stand Approach & Graceful Pickup (`FETCH_CANDLE`)** — The Host turns toward the ornate 24K brass `Padma Peetha` candle stand draped with marigold and jasmine garlands, bends down smoothly to lift the lit candle, and turns back.
3. **Close-Up Candle Offering (`OFFER_CANDLE`)** — Cinematic portrait framing as the full Host extends the sacred candle (`Grab the Candle` button, direct candle click/tap, or `Enter`/`Space`).
4. **Manual 5-Direction Lamp Ignition (`LIGHT_LAMP`)** — Zero floating hands: the guest controls the beeswax candle directly (mouse, touch drag, or arrow/`WASD` keys) to light each of the 5 fluted spouts:
   - **Realistic 2-Ply Twisted Cotton *Thiri*:** Helically braided cotton wicks soaking inside a brimming golden sesame oil basin (`KV_OilPool`) with an amber-to-charred-tip gradient.
   - **Gentle Auto-Swirl & Candle Pullback:** After each wick ignites, the candle gracefully pulls back from the rim while the *Kuthu Vilakku* slowly swirls the next unlit wick forward.
5. **Grand Illumination Finale (`CELEBRATION`)** — Immediate cubic-smoothstep camera pullback showcasing all five flames, swirling golden sanctum Chakra (`TH_Sanctum_Golden_Mandala`), volumetric god-rays, gleaming *Poo Kolam* floor mandala, and full 360° `OrbitControls` exploration.

---

## Tech Stack

| Layer | Technologies & Implementation |
| :--- | :--- |
| **Frontend & Bundler** | **Vite 6** (`^6.0.0`), Vanilla ES Modules, Semantic HTML5, CSS3 (`Cinzel` & `Plus Jakarta Sans`) |
| **3D WebGL Engine** | **Three.js** (`^0.172.0`) — `WebGLRenderer`, `ACESFilmicToneMapping`, `SRGBColorSpace`, `GLTFLoader`, `InstancedMesh`, `OrbitControls` |
| **Post-Processing & Shaders** | `EffectComposer`, `RenderPass`, `UnrealBloomPass`, `OutputPass`, custom GLSL flickering multi-zone flame shaders, GPU wind-sway vertex shader, volumetric god-ray cones, planar `Reflector` granite floor |
| **Audio & Lip-Sync** | Web Audio API procedural temple bell harmonics, pentatonic ignition chimes, filtered flame whoosh + Web Speech API (`en-IN` preference) viseme driver (`src/audio/ceremonyAudio.js`) |
| **3D Asset Authoring (`bpy`)** | **Blender 5.3 LTS Python (`bpy` & `bmesh`)** procedural sculpting, Kanjeevaram zari textile synthesis, Rigify armature binding, glTF 2.0 / Draco export |
| **Deployment** | Static Vite SPA configured for **Vercel** (`vercel.json` & `.vercelignore`) |

---

## Repository Structure

```text
├── index.html                  # Ceremonial stage shell, typography, and minimal HUD
├── package.json                # Vite 6 & Three.js dependencies
├── vercel.json                 # Vercel Vite build configuration
├── public/
│   └── models/
│       ├── kuthu_vilakku_blender.glb   # Peacock Kuthu Vilakku, oil pool & 2-ply twisted thiri wicks
│       ├── saree_host_blender.glb      # Rigged Host character in Kanjeevaram silk & jasmine
│       └── temple_hall_blender.glb     # Dravidian mandapam, Lord Vinayagar, garlands & side lamps
├── src/
│   ├── main.js                 # Phase state machine, camera choreography, lamp swirl & candle pullback
│   ├── style.css               # Ceremonial gold/crimson UI styling
│   ├── audio/
│   │   └── ceremonyAudio.js    # Procedural temple bells, ignition chimes & speech viseme stream
│   └── scene/
│       ├── candleAndFlame.js   # Beeswax candle + custom GLSL multi-zone flame & glow halo sprites
│       ├── characterAnimator.js# Skeletal pose blending, 2-bone IK & bend-down pickup motion
│       ├── inauguralHall.js    # Temple loader, Chakra rotation, Poo Kolam, floral brass stand & bokeh
│       ├── kuthuVilakku.js     # 5-spout flame anchors, spark bursts & oil/wick PBR tuning
│       └── sareeSystem.js      # Host GLB loader & WebGL PBR material conditioning
└── blender/
    ├── hero_pipeline/          # Hero assembly & Cycles studio pipelines (Host, Vinayagar, Master)
    └── modules/                # Modular bpy sculptors (Peacock lamp, Vinayagar, Saree, Hair, Jewelry)
```

---

## Local Development

### Prerequisites
- **Node.js** `>= 18` and **npm**
- *(Optional, only to regenerate `.glb` assets from Python sources)* **Blender 5.3 LTS**

### Run Locally
```bash
npm install
npm run dev
```
Open the local Vite URL printed in the terminal (default `http://localhost:5173`), click **Begin Inaugural Ceremony**, and guide the candle flame to light all five spouts of the *Kuthu Vilakku*.

### Production Build
```bash
npm run build
npm run preview
```

### Regenerating Blender 3D Assets *(Optional)*
```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 -P "blender/modules/build_peacock_lamp.py"
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 -P "blender/hero_pipeline/build_host_hero.py"
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 -P "blender/modules/hero_vinayagar_sculpt.py"
```

---

## Deploying to Vercel

This project includes [`vercel.json`](vercel.json) and [`.vercelignore`](.vercelignore) so only the Vite frontend source and the three runtime `.glb` bundles are deployed:
- **Via Git Integration:** Connect this GitHub repository in Vercel — framework (`vite`), build command (`npm run build`), and output directory (`dist`) are configured automatically.
- **Via CLI:** Run `npx vercel --prod` from the repository root.
