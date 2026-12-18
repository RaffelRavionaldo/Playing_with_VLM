# video_image_chat

Chat with an **image**, a **video** (frames *and* audio) or your **webcam** from the command line.

- **Video** -> `Qwen/Qwen2.5-Omni-3B` (default; 7B optional). Understands frames and speech/sounds.
- **Image** -> `Qwen/Qwen2.5-VL-3B-Instruct`.
- **Webcam** -> the same image model, answering every few seconds. You can change the question live.

> Status: work in progress. Image chat and video chat (notes made in parts, re-examination of the video)
> have been run on an 8 GB laptop GPU. The separate audio pass, the webcam mode and LoRA/QLoRA adapters
> are tested with stand-in models only, not yet with the real models.

## Install

```bash
pip install torch transformers accelerate bitsandbytes peft
pip install "qwen-omni-utils[decord]" qwen-vl-utils
pip install opencv-python pillow
```

Notes:
- Install a CUDA build of PyTorch (see pytorch.org). `bitsandbytes` is needed for 4-bit loading.
- The first run downloads the models from Hugging Face (Qwen2.5-Omni-3B is about 12 GB).
- If `decord` cannot be installed on your system, `qwen-omni-utils` can fall back to other video readers.

## Run

Before run the models, I suggest you to get the HF tokens first.

1. Go to huggingface.co , then in the top right corner (your profile photo), click there.
2. click settings > access tokens, then create the tokens (Read type)
3. put it on your command prompt : 

```bash
set HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
```

Run from this folder. Settings live in `config.py`; command-line options only override the input for one run.

```bash
python main.py --input samples/coffee.mp4     # video
python main.py --input samples/photo.jpg      # image
python main.py --source webcam                # webcam
```

## How each input works

### Video

A video is handled in two layers: first it is turned into **detailed text notes** (once), then you chat from those notes. Only when the notes cannot answer, the video is examined again.

**1. Making the notes (once per video)**

1. **Parts.** The video length is read with OpenCV. A model call can only hold so many frames before the GPU runs out of memory (it grows very fast with frames x pixels per frame), so a video is cut **by time** into parts of `FRAMES_PER_CHUNK` frames. At `VIDEO_FPS = 2` and 12 frames per part, a part is 6 s long. Neighbouring parts overlap by `CHUNK_OVERLAP_RATIO` (default 15%), so speech and actions on a boundary are not cut in half. For example, a 20 s video becomes 0:00-0:06, 0:05.1-0:11.1, 0:10.2-0:16.2 and 0:15.3-0:20. Videos that fit in about 1.25 parts are processed in a single call. `ONE_GO = True` never splits: the whole video goes into one call with at most `FRAMES_PER_CHUNK` frames spread evenly over it, so the real fps drops to `FRAMES_PER_CHUNK` divided by the video length (best for clips up to roughly 10-15 s). `FRAMES_PER_CHUNK = None` also never splits, with `VIDEO_MAX_FRAMES` as the limit.
2. **Frame sampling.** Inside a part the frames are spread evenly (for a 25 fps camera and `VIDEO_FPS = 2` about every 12th frame is used), at most `FRAMES_PER_CHUNK` of them, each resized to at most `VIDEO_MAX_PIXELS`.
3. **Audio pass** (when `USE_AUDIO_IN_VIDEO = True` and `AUDIO_SEPARATE = True`, the default). The whole soundtrack is processed **once**, on its own: a word-for-word transcript (names, brands, model names and numbers exactly as heard) plus other sounds and tone of voice. It needs very little memory and speech is never cut at a part boundary.
4. **Frame passes.** Every part is a separate model call that looks at the frames only and writes notes with a time label, for example `[0:05.1-0:11.1]`.
5. The frame notes are written with a mild repetition penalty (`NOTES_REPETITION_PENALTY`), and sentences that still repeat are cut out afterwards, because a small model can otherwise loop on one sentence until the length limit. Chatty closers such as "If you have any other questions, feel free to ask." are removed from every reply, so they never reach the notes. The notes are the audio section followed by the labelled parts. The default question (`DEFAULT_PROMPT`) is answered from them as a short summary of what is seen, and the transcript of what was said is added to it word for word (a small model's own summary often skips the speech).

With `AUDIO_SEPARATE = False`, sound and frames are processed together inside each part instead (no separate audio pass). In our tests the model hears speech noticeably worse that way (it wrote "不过X7 pro" for "Poco X7 Pro", while the audio-only pass wrote it exactly, in 2 s instead of 50 s), so `True` is the recommended setting. If you want sound and frames together, use it with `ONE_GO = True` on a short clip.

**2. Chatting**

- Each question is answered from the **notes + chat history** (fast, little memory). The notes are given to the model in two blocks: what was **seen** (by time range) first, then any extra details, and the **transcript of what was said** last, closest to your question, because a small model forgets what is far away. A name, brand or number that was only spoken is found in the transcript; a design or color that was only visible is found in the descriptions.
- A message that asks to look again or complains about the last answer ("look again", "are you sure", "I was asking about the nose", "coba lagi", ...) skips the notes and examines the video right away; the final answer is then written for the rewritten neutral question.
- Every answer from the notes is checked with a very short YES/NO question: does it really give what you asked for? An off-topic answer (the phone's design when you asked for its brand) counts as a miss (`VERIFY_ANSWERS`).
- If the notes do not contain the answer, or the model answers with a miss such as "I can't see ...", "I can't determine ... from the notes", "... is not described" or "... is not mentioned in the notes", the video is **examined again** for that question:
  1. **Neutral question.** A follow-up such as "please look again" or "are you sure? he has a nose" is first rewritten into a neutral standalone question ("What does his nose look like?"), using your earlier questions to resolve words like "it" or "again". The video is searched for the *topic*, not for your claim, so the model cannot simply repeat what you said (`REWRITE_FOLLOWUPS`).
  2. **Part by part, stop at the first hit.** The parts are watched again in order, at the `VIDEO_LOOK_FPS` / `VIDEO_LOOK_MAX_FRAMES` / `VIDEO_LOOK_MAX_PIXELS` settings (fewer frames at a higher resolution, because that is where small details are found). As soon as one part gives evidence, the search stops (`LOOK_STOP_AT_FIRST_HIT`), except for questions that need several parts ("difference", "compare", "both", "all", "how many" ...), which check every part and combine the evidence.
  3. **Evidence must be concrete and about the topic.** The model is asked for concrete visible details and must name the thing the question is about (the nose, the lips, the logo). Replies that are a miss, chatty filler ("I will look again.", "Yes, I am sure.") or too short to be a fact are thrown away. The rest must be about the topic: it uses a meaningful word of the question, or the YES/NO check says it answers it. A generic description of the scene ("a person in a green shirt and headphones") is therefore not accepted as evidence about the lips, and the next part is tried.
  4. **Audio only as a last resort.** If no part shows anything and the soundtrack has its own pass, the audio is listened to again with the question. If the notes already contain a transcript, a question about something that was said is answered from it and never needs this step.
  5. The evidence is **added to the notes** with where it was found (for example `found at 0:05.1-0:11.1`), so the video never has to be examined again for it.
  6. The final answer is written **from the updated notes** to your original message, so yes/no and negative questions ("it's not Spider-Man?") stay consistent with the evidence.
- If nothing is found anywhere, you get an honest "could not see or hear that clearly enough" message, and nothing is saved.
- `/look <question>` forces this examination. `/listen` transcribes the soundtrack again and adds it to the notes (useful for a session whose notes have no transcript); `/listen <question>` asks about the audio only.

**3. Cost** (N = number of parts)

| Step | Model calls |
|---|---|
| Notes | 1 audio + N frame passes, then 1 text call for the default answer |
| Question answered from the notes | 1 text call |
| Examination | 1 text call to rewrite the question + up to N frame passes (it stops at the first part with evidence) + 1 audio pass only when no frames showed anything + 1 text call for the final answer |

**4. Saving.** Everything is saved to `output_json/<video name>.json` after every turn: the notes (also stored separately as `audio_notes` and `visual_notes`), the evidence added later, the chat history and the parts the video was split into. Opening the same video again offers to resume, which skips all of the processing above.

Reading the audio track needs `ffmpeg` to be available on the system. If a video has no readable audio, the notes say so and the frames are still processed.

### Image
1. The image and the default question are sent to the image model; the answer is shown.
2. You chat. The image is sent along with every turn (cheap compared to video). A short system prompt tells the model to describe what is visible, including clothing, hair and facial features when asked, and never to say who a real person is. Loops and chatty closers are removed from the replies, as for video.
3. A small JSON file with the chat history is saved to `output_json/<image name>.json`.

### Webcam
1. The camera view stays smooth; the model runs in a background thread.
2. After each answer finishes, wait `WEBCAM_INTERVAL_SECONDS`, then send the newest frame with the current question to the image model.
3. The question and the latest answer are drawn on the window. Press **`t`** to type a new question inside the window (**Enter** = ok, **Esc** = cancel). It is used right away without stopping the stream. Press **`q`** to quit.
4. Set `SAVE_WEBCAM_VIDEO = True` to record the window, overlay included.

The overlay uses OpenCV's built-in font, so only plain ASCII characters are displayed (accents are dropped).

## Chat commands (image and video)

| Command | What it does |
|---|---|
| `/load <path>` | open another image or video |
| `/look <question>` | (video) watch the video again for this question |
| `/notes` | (video) print the notes, including details added later |
| `/listen [question]` | (video) without a question: transcribe the soundtrack again and add it to the notes; with a question: ask about the audio only |
| `/reset` | clear the chat history (video notes are kept) |
| `/help`, `/quit` | help, exit |

## Normal, LoRA and QLoRA

An **adapter** is a small file with extra weights produced by fine-tuning. The base model is not changed; the adapter is placed on top of it.

| `ADAPTER_PATH_*` | `LOAD_IN_4BIT` | Mode | What happens |
|---|---|---|---|
| `None` | any | **normal** | the base model runs as it is |
| set | `False` | **LoRA** | the base model is loaded at normal precision, the adapter is placed on top |
| set | `True` | **QLoRA** | the base model is loaded in 4-bit (much less VRAM), the adapter is placed on top |

- At inference time, LoRA and QLoRA differ only in whether the base model is 4-bit. The real difference is during **training**: QLoRA trains the adapter on top of a 4-bit model, so fine-tuning fits on small GPUs. An adapter trained with QLoRA works best on a 4-bit base model.
- `TORCH_DTYPE` (`float16` / `bfloat16` / `float32`) sets the precision. Avoid `float32` (twice the memory).
- Adapters are created by the `fine_tuning/` folder. A video adapter must match `VIDEO_MODEL`, an image adapter must match `IMAGE_MODEL`.

## Memory tips (8 GB VRAM)

- Keep `LOAD_IN_4BIT = True`.
- Video is the hungriest input. Its memory use grows very fast with (frames x pixels per frame) **in one call**. If you get CUDA out-of-memory, lower `FRAMES_PER_CHUNK` first, then `VIDEO_MAX_PIXELS` (first pass) or `VIDEO_LOOK_MAX_FRAMES` / `VIDEO_LOOK_MAX_PIXELS` (examination). More frames per call means a smaller picture per frame: a rough budget is 12 frames at about 665x665, 8 frames at about 770x770, or 50 frames at only about 300x300.
- Only one model is kept in memory: switching between an image and a video with `/load` unloads one model and loads the other, which takes a moment.
- Try the 7B models only after the 3B models work.

## Folder layout

```
video_image_chat/
├── config.py          # all settings, grouped by title
├── main.py            # command-line entry point
├── models/            # video_model.py (Omni), image_model.py (VL), loading.py, model hub
├── chat/              # session.py (notes, fallback, history), storage.py (JSON)
├── inputs/            # sources.py (file type), webcam.py (live view + typing)
├── tools/             # debug_audio_in_video.py (why is speech missing?)
├── samples/           # put demo images/videos here
└── output_json/       # one JSON file per image/video
```

## Debugging the audio

If speech is missing from the notes, `tools/debug_audio_in_video.py` loads the video model once and runs ten small experiments on the same video: frames and audio together without a text prompt (like the Hugging Face example), with a text question, with this project's video settings, with the real sample fps handed to the processor, audio on its own, and cases that cut out one time window of the video the way the notes are made part by part (with a focused question and with the real notes prompt, each with and without the real sample fps handed to the processor, plus one sampled at 2 fps). It prints what the model wrote for each and whether a word you expect to be spoken was heard:

```bash
python tools/debug_audio_in_video.py samples/test_video.mp4 --word poco --window 3.2 7.2
```

Background: when sound and frames go in together (`AUDIO_SEPARATE = False`), the Qwen2.5-Omni processor lines the audio up with the frames in 2-second chunks and assumes the frames were sampled at 2 fps unless it is told otherwise. This project samples at `VIDEO_FPS` (and a short part holding `FRAMES_PER_CHUNK` frames is sampled at exactly that rate), so the two can be out of step; `PASS_FPS_TO_PROCESSOR = True` (the default) hands the real rate to the processor. With `AUDIO_SEPARATE = True` (the default) the soundtrack is its own input and this cannot happen.

## Known limits

These are limits of small (3B) models on a laptop GPU, not bugs in the flow:

- **Small details.** A face in a wide photo, a logo or a pattern needs resolution. For images raise `IMAGE_MAX_PIXELS` (for example `1024 * 28 * 28`); for video raise `VIDEO_LOOK_MAX_PIXELS` and keep `VIDEO_LOOK_MAX_FRAMES` small.
- **Invented details.** The model can describe things that are not there (for example "the eyes are below the nose") and can give a confident answer to a question about something it cannot see. The checks in this project catch many misses, not all of them.
- **Refusals about faces.** The image model is trained to be careful with photos of people. It may answer "I'm sorry, but I can't assist with that." to a question about a face and answer the same question when it is asked again. That comes from the model, not from this code. The system prompt asks it to describe visible features and never to identify anyone, and a plainly worded question ("describe the shape of the nose visible in the photo") also helps.
- **Words like "it" and "that".** In a follow-up such as "what is the shape of it?" a 3B model may pick the wrong thing that "it" refers to. It tends to choose the object with the richest earlier description, not the most recent one. When the video is watched again, the last few question/answer pairs are given as context (`LOOK_CONTEXT_TURNS`), which fixes missing nouns ("how about the case?"), but not every pronoun. Naming the object ("what is the shape of the glasses?") is the reliable way.
- **Typo** A typo can lead the answer from the models becomes wrong, for the example in the images input at samples/test_images, a same question with one of them have a typo lead the models to give wrong answer.

![alt text](output_video/typo_at_images_input.png)

- **Speech.** A word spoken only once can be misheard ("Poco" heard as "不过"). The audio-only pass is the most accurate; `/listen` shows the transcript.
- **Speed.** Frames are expensive. Re-examining a part with `VIDEO_LOOK_FPS = 5`, `VIDEO_LOOK_MAX_FRAMES = 15` and 768-pixel frames took about 47 s per part on an 8 GB laptop GPU, while 8 frames at 2 fps took about 7 s.