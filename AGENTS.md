# C++ 3D Styles

For an existing film, start with the [film index](films/README.md). The 630 numbered styles and the longer films have separate numbering.

For [Night Shift](films/night-shift/README.md), work in `films/night-shift`. Run `python3 tools/studio.py --list` to find a film and `python3 tools/studio.py 08 --list` for its shots. Substitute the requested film number. Keep the original shot IDs, including leading zeros and letters. Build only the shot you need with `python3 tools/studio.py 08 --preview 07`. Keep the shared `common` and `tools` folders alongside the film directories.

For the Hong Kong short [Twelve Steps from the Sea](films/twelve-steps-from-the-sea/README.md), start in that directory. Run `python3 tools/preview.py --list` and open only the shot you need.

For [Parkour](films/parkour/README.md), start in that directory. Run `python3 tools/print.py --list` for shot ranges. The C++ picture and breakdown build offline. The optional stacked comparison requires a matching local reference supplied by the user. Keep source footage, sound and output files out of Git.

For a new film, start with the [Code to Video (C++) skill](skills/code-to-video-cpp/SKILL.md). For a style lookup, run the commands below from the repository root. Python 3.9 or later is enough.

1. **Choose a look.** Use a pasted recipe directly. For a style number, name or viewer link, run `python3 styles.py show 503` with that key. Otherwise use `python3 styles.py find "rain soaked neon reflections"` with a few visual clues. Return up to three options and explain your choice. If the user wants to choose, wait for their pick.
2. **Open only the chosen example.** Substitute its number for 503. Run `python3 styles.py code 503` to locate the relevant functions and `python3 styles.py extract 503 ./study-503` to get an editable copy. Follow its README. Preserve the original.
3. **Make the film.** Adapt the technique to the user's story. Test the hardest moment in motion, then render and review the finished film using the skill. Deliver the MP4 and editable source. Flag any review you could not complete.

If rendering is slow and the computer has an NVIDIA card, [gpu/README.md](gpu/README.md) shows how to draw a study on it.

Stop at the requested step. Keep the catalogue, viewer and unrelated media out of context. With file access alone, read `skills/code-to-video-cpp/library/recipes/503.json` for the chosen number.

[Repository maintenance](docs/maintainers.md)
