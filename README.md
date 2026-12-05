# 3D Hub: Bryce-Style Landscapes for Aseprite

3D Hub is a set of twelve Lua tools, plus a launcher, that I made for Aseprite. They paint 1997 Bryce 3D–style landscapes and cityscapes: gradient skies with twin suns, fractal mountains, storm decks, monolith cities and glass domes on mirror plains, reflective water, fog, god rays, lens flares, depth of field, and a "1997 render" finish.

Every tool can render a still or a seamless 128-frame loop. Each one writes to its own layer (or a new sprite) and shares one scene — mood, horizon, sun, and camera — with the others, so the tools stack into one picture. Everything is drawn by the scripts; no images or fonts are bundled.

![All twelve tools](showcase/all_tools.png)

If you like these, I also made [FX_Hub](https://github.com/SeekingBeauty/FX_Hub), a pack of looping GIF effects (free on [itch.io](https://seekingbeauty.itch.io/fx-hub-looping-gif-effects-for-aseprite)), [Aseprite Scenes](https://github.com/SeekingBeauty/Aseprite_Scenes), three looping 540×540 animations, and [Visual MIDI Stages](https://github.com/SeekingBeauty/Visual_MIDI_Stages), browser tools that turn MIDI into animated visuals.

## Tools

**Sky Lab.** The backdrop: a Bryce sky with a sun (or twin suns, a moon, or a ringed planet), a horizon glow, twinkling stars, and a calm sea, haze, or dark plain below the horizon.

![Sky Lab](showcase/heroes/Sky_Lab_3D.png)

**Fractal Terrain.** A ray-marched landscape in true perspective — alpine peaks, mesas, canyons, islands, or rolling hills — fading into the haze. In a loop, the camera can glide forward over terrain that repeats exactly.

![Fractal Terrain](showcase/heroes/Fractal_Terrain_3D.png)

**Storm Clouds.** A cloud ceiling with sun-lit edges and thunderheads on the horizon, tucked behind buildings and mountains. The deck drifts in a seamless loop.

![Storm Clouds](showcase/heroes/Storm_Clouds_3D.png)

**Monolith City.** Black-glass slabs, chrome towers, spires, and floating orbs on a mirror, glass, checkerboard, marble, grid, or matte plain. A loop can drive you down the avenue.

![Monolith City](showcase/heroes/Monolith_City_3D.png)

**Domes & Bridges.** Glass, pearl, and gold domes on drums, with arched viaducts and arcades, like a Bryce dream city on glass water.

![Domes & Bridges](showcase/heroes/Domes_Bridges_3D.png)

**Reflective Water.** Turns everything below the horizon into water that mirrors the sky, city, or mountains, with ripples, long swells, or a choppy ocean, and a sparkling sun path.

![Reflective Water](showcase/heroes/Reflective_Water_3D.png)

**Mirror Ground.** The classic Bryce floor: a perfect mirror, black glass, glossy checkerboard, polished marble, glowing grid, or matte plain, reflecting the whole picture.

![Mirror Ground](showcase/heroes/Mirror_Ground_3D.png)

**Fog & Haze.** Distance haze, low ground fog that peaks rise out of, drifting valley mist, or a sea-mist bank, colored by the mood and lit where the sun shines through.

![Fog & Haze](showcase/heroes/Fog_Haze_3D.png)

**God Rays.** Shafts of light streaming from the sun through gaps in the clouds, between towers, and over peaks.

![God Rays](showcase/heroes/God_Rays_3D.png)

**Lens Flare.** A 1997 flare on the sun: a glowing core, a 4- or 8-point glint, a rainbow halo, an anamorphic streak, and a chain of round ghosts. It dims when the sun is behind a tower or a cloud.

![Lens Flare](showcase/heroes/Lens_Flare_3D.png)

**Depth of Field.** Camera focus from the scene's depth: what is nearer or farther than the focus blurs, with a soft glow on highlights, or a tilt-shift miniature band.

![Depth of Field](showcase/heroes/Depth_of_Field_3D.png)

**Retro 1997 Finish.** Makes the whole picture look like a 1997 render or a web image of that era: color banding, dither, looping film grain, optional CRT scanlines, vignette, and color bleed.

![Retro 1997 Finish](showcase/heroes/Retro_1997_Finish_3D.png)

`3D_Hub.lua` is the launcher. It shows animated tiles for all twelve tools in two groups, Scenes and Surfaces, air & lens. Click a tile to open that tool's dialog.

A good order to stack them is Sky, then a scene (Terrain, City, or Domes), then Clouds, Water or Mirror, Fog, God Rays, Lens Flare, Depth of Field, and Retro. Other orders work too.

## Example scenes

These are pictures I built by stacking the tools. The loops are seamless 128-frame animations.

**Stormy Gold monoliths on a mirror plain.**

![Stormy Gold monoliths](showcase/stormy_monoliths_loop.gif)

**Dreamlike twin suns over glass water with domes.**

![Twin suns over glass water](showcase/twin_suns_glass_sea_loop.gif)

**Classic 1997 dusk canyon.**

![Dusk canyon](showcase/dusk_canyon_loop.gif)

**Bryce Blue Noon islands.**

![Blue noon islands](showcase/blue_noon_islands_loop.gif)

**Hidden glory.** A dusk mountain scene with a few quiet Christian images worked into the clouds, the peak, and the water.

![Hidden glory](showcase/hidden_glory_loop.gif)

**Night Glow grid city.** (A still, to keep this repo a reasonable size.)

![Night Glow grid city](showcase/night_grid_city.png)

## Install

1. In Aseprite, choose **File > Scripts > Open Scripts Folder**.
2. Copy all 13 `.lua` files from this folder into it (keep them together so the hub can find the others).
3. In Aseprite, choose **File > Scripts > Rescan Scripts Folder** (or restart Aseprite).
4. Run **3D_Hub** from the Scripts menu, or open any tool directly (for example `Sky_Lab_3D`).

Tested on Aseprite 1.3.x (I use 1.3.18.6). The tools paint in RGB. If the active sprite is indexed or grayscale, the tool asks whether to convert it to RGB, render into a new sprite, or cancel.

Aseprite may ask about writing a file if you use the batch/test parameters. In normal use the tools do not write files.

## How it's made

The scenes are classic procedural graphics (math and code, not image-generation models). AI coding assistants helped write and debug the Lua; I direct, review, and test.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
