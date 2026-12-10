# Gate fixtures

Nothing here is a media file. The synthetic fixtures are made by ffmpeg in CI (`gate.sh`). The
real clips are listed in `clips.toml`, fetched in CI only by `fetch-clips.sh` (sha256-pinned)
and used by the `gate-clips` job ([docs/gate.md](../../docs/gate.md)). Frames scaled from them
appear only in the job's artifacts: 256x256 crops of the worst frames.

## Attribution

- **Big Buck Bunny**: (c) copyright 2008, Blender Foundation, www.bigbuckbunny.org. Licensed
  under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
- **Tears of Steel**: (c) copyright Blender Foundation, mango.blender.org. Licensed under
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
- **Sparks**: Netflix Open Content, opencontent.netflix.com. Licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as the licence text shipped in
  the title's folder states; `fetch-clips.sh` checks that text on every run and leaves the
  clip out if it does not name CC BY 4.0.
- **Sol Levante**: Netflix Open Content, opencontent.netflix.com. Licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as the licence text shipped in
  the title's folder states; checked as for Sparks.

The crops in the artifacts are changed from the originals: cropped, scaled by yuvscale and by
zscale, for Sparks converted from PQ to HLG, and for Sol Levante converted to 8-bit 4:2:0.
