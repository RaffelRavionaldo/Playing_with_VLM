"""All prompt texts, marker lists and fixed messages of the chat sessions (no logic)."""
from __future__ import annotations





NOT_IN_NOTES = "NOT_IN_NOTES"
"""Word the model must answer with when the notes cannot answer the question."""

NOT_VISIBLE = "NOT_VISIBLE"
"""Word the model must answer with when even the video does not show or say what is asked."""

REFUSAL_MARKERS = (
    "can't see", "cannot see", "can not see", "can't describe", "cannot describe",
    "unable to", "not able to", "i'm not sure", "i am not sure", "i don't know", "i do not know",
    "don't have the ability", "do not have the ability", "no ability",
    "can't determine", "cannot determine", "can't tell", "cannot tell", "can't find", "cannot find",
    "couldn't find", "from the notes", "not clear", "unclear", "not visible",
    "do not contain", "does not contain", "don't contain", "doesn't contain", "not contain", "no mention",
    "already looked", "i have already", "based on the notes", "the information i have", "notes i have",
    "not described", "no description", "not shown", "not available", "not listed",
    "not mentioned", "doesn't mention", "does not mention", "not in the notes", "no information",
    "not specified", "not provided", "not stated",
    "the notes", "my notes", "don't provide", "do not provide", "doesn't provide", "does not provide",
    "not enough information", "isn't provided", "isn't mentioned", "isn't specified", "catatan",
    "tidak bisa", "tidak dapat", "tidak tahu", "tidak yakin", "tidak terlihat",
    "tidak disebutkan", "tidak ada informasi", "tidak dapat menentukan", "tidak jelas",
)
"""A small model often refuses in plain words instead of using the NOT_IN_NOTES / NOT_VISIBLE keywords."""

FILLER_MARKERS = (
    "i will look", "i'll look", "let me look", "let me check", "feel free to ask", "any other questions",
    "i am sure", "i'm sure", "of course", "sure,", "as an ai",
)
"""Chatty replies that carry no evidence ("I will look again.", "Yes, I am sure.")."""

NOTE_FOUND = "not in the notes: watched the video again and saved the detail"

NOTE_NOT_FOUND = "watched the video again, but could not see or hear that clearly enough"

NOTE_FROM_TRANSCRIPT = "answered from the transcript of what was said"

TRANSCRIPT_ANSWER_TEMPLATE = (
    "Below is the transcript of what was said and heard in a video. If the transcript contains the answer to "
    "the question, answer in one short sentence and use the exact words of the transcript for names, brands "
    "and numbers. If the transcript does not contain the answer, reply with exactly the single word "
    "{sentinel} and nothing else.\n\n=== TRANSCRIPT ===\n{transcript}\n=== END OF TRANSCRIPT ===\n\n"
    "Question: {question}"
)

OMNI_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)

NOTES_PROMPT = (
    "Write detailed, factual notes about this video that will be used later to answer questions without "
    "watching it again. Describe, in time order: the setting and background; every person (appearance, "
    "clothing); objects with their colors, materials and brands if visible; actions and gestures; and any "
    "on-screen text. If several similar objects or people appear (for example two phones), describe each one "
    "separately and say which one comes first, second, and so on. "
    "Write at most about 12 short factual sentences and do not repeat yourself. Then add a "
    "last line that starts with \"SAID:\" and quote every spoken word you can make out, exactly as heard, "
    "paying special attention to names, brands, model names and numbers. Do not guess about things you "
    "cannot see or hear."
)

NOTES_PROMPT_VISUAL = (
    "Watch the whole video carefully. Write detailed, factual notes that will be used later to answer "
    "questions without watching the video again. Include, in time order: the setting and background; "
    "every person (appearance, clothing); objects with their colors, materials, patterns, brands and any "
    "text or logos if visible; actions and gestures; and any on-screen text. If several similar objects or "
    "people appear (for example two phones), describe each one separately and say which one comes first, "
    "second, and so on. The sound is handled "
    "separately, so do not describe speech or sounds. Be specific, write at most about 10 short "
    "factual sentences, do not repeat yourself, and do not guess about things you cannot see."
)

AUDIO_NOTES_PROMPT = (
    "Listen carefully to the audio. First write everything that is said as a word-for-word transcript, "
    "in the language it is spoken. Pay special attention to names, brands, model names, numbers and "
    "spelled-out words, and write them exactly as heard. Then briefly describe the tone of voice and "
    "any other sounds (music, noise, objects). If nobody speaks, say so."
)

AUDIO_QUESTION_TEMPLATE = (
    "Listen carefully to the audio of this video. Report the exact words that are said (in quotes) or the "
    "sounds that are heard and that are relevant to the question below, in one or two plain sentences. "
    "Never just repeat or agree with the question and never guess. If nothing in the audio is relevant, "
    "reply with exactly the single word {not_visible} and nothing else.\n\n"
    "{context}Question: {question}"
)

IMAGE_SYSTEM_PROMPT = (
    "You answer questions about the image you are given. Describe what is visible, including the clothing, "
    "hair and facial features of people when asked. Never try to say who a real person is."
)

ANSWER_FROM_NOTES_INSTRUCTION = (
    "You are answering questions about a video that you watched earlier. Below are your notes about it. "
    "Answer the user's questions using only these notes, and keep the answer concise. "
    "The notes hold two kinds of information: descriptions of what is SEEN (by time range) and a "
    "transcript of what was SAID and heard. Use both: a name, brand or number may appear only in the "
    "transcript, and a design or color may appear only in the descriptions. "
    "When asked to describe the video, write a short summary of 3 to 5 sentences that also gives the gist "
    "of what was said, and merge repeated information (the time ranges in the notes overlap). "
    "The time ranges are consecutive parts of ONE continuous recording made by one camera, so the same "
    "person and place usually appear in several of them: describe them once, and do not present them as "
    "different people or scenes unless the notes clearly say that the scene changed. "
    "Always reply in the language of the user's latest message (for example, reply in Indonesian "
    "if the message is written in Indonesian). "
    "If the notes do not contain the information needed, or if the user asks you to look again, "
    "try again, zoom in or check the video, reply with exactly the single word {sentinel} and nothing else. "
    "Never write sentences such as \"I can't determine this from the notes\" or \"I cannot see the video\": "
    "reply with {sentinel} instead, and the video will be watched again.\n\n"
    "=== VIDEO NOTES ===\n{notes}\n=== END OF NOTES ==="
)

CHUNK_NOTES_PREFIX = (
    "This clip is part {index} of {total} of a longer video and covers {start} to {end} of it. "
    "Describe only what happens in this clip. "
)

MERGE_TEMPLATE = (
    "Different parts of a video were checked for this question: {question}\n"
    "Evidence per time range (overlapping ranges can repeat the same thing):\n{answers}\n\n"
    "Combine the evidence into one short description (one to three sentences). "
    "Do not add anything that is not in the evidence, and do not answer with only yes or no."
)

VERIFY_TEMPLATE = (
    "Check whether an answer really gives what the question asks for. An answer about something else, "
    "or one that only mentions related facts, is NO.\n\n"
    "Question: What is the brand of the phone?\nAnswer: The phone has a Spider-Man design.\nVerdict: NO\n\n"
    "Question: What color is the shirt?\nAnswer: The shirt is green.\nVerdict: YES\n\n"
    "Question: How about the nose?\nAnswer: The person is wearing glasses.\nVerdict: NO\n\n"
    "Question: What kind of Poco is it?\nAnswer: It is a Poco X7 Pro.\nVerdict: YES\n\n"
    "Question: {question}\nAnswer: {answer}\nVerdict:"
)

MULTI_PART_WORDS = (
    "difference", "different", "compare", "comparison", "both", "each", "every", "all ", "how many", "list",
    "perbedaan", "beda", "bandingkan", "dibandingkan", "kedua", "semua", "setiap", "berapa banyak", "daftar",
)
"""Words that mean the answer needs evidence from SEVERAL parts, so the search must not stop at the first hit."""

LOOK_REQUEST_MARKERS = (
    "look again", "looking again", "looking it", "look at it", "look at the video", "check again",
    "check the video", "try again", "watch again", "zoom", "are you sure", "i was ask", "i asked about",
    "not what i asked", "that's not what", "that is not what",
    "coba lagi", "lihat lagi", "periksa lagi", "cek lagi", "bukan itu", "aku tanya", "saya tanya", "yakin?",
)
"""Messages that ask to look again or complain about the last answer: the video is examined right away."""

FILLER_CLOSERS = (
    "feel free to ask", "feel free to let me know", "any other questions", "let me know if", "hope this helps",
)

REWRITE_TEMPLATE = (
    "Rewrite the user's latest message as ONE short, neutral, standalone question about the video. "
    "Use the earlier exchange only to resolve words such as \"it\", \"that\", \"they\" or \"again\". "
    "Such a word refers to the subject of the MOST RECENT exchange (the last question and its answer), "
    "not to an older one. Name that subject in the new question (for example, if the last exchange was "
    "about a hat, \"what color is it?\" becomes \"What color is the hat?\"). "
    "Remove opinions, claims and assumptions (for example \"are you sure? he has a nose\" becomes "
    "\"What does his nose look like?\"). Output only the question.\n\n"
    "Earlier exchange (oldest first):\n{earlier}\n\nLatest message: {question}"
)

LISTEN_MISS_MESSAGE = "I listened to the audio again, but nothing in it answers that."

NOT_FOUND_MESSAGE = "I watched the video again, but I could not see or hear that clearly enough to answer."

VIDEO_QUESTION_TEMPLATE = (
    "Watch the video closely (check every frame, including small objects and details){listen}. "
    "Find what is relevant to the question below and describe it with concrete visible details "
    "(shape, size, color, position, text) in one or two plain sentences. Your answer must name the thing "
    "the question is about (for example the nose, the lips or the logo). Report only what you actually see: "
    "never just repeat or agree with the question, never answer with only yes or no, and do not talk about "
    "yourself. If a detail is small, partly hidden or blurry, still describe your best observation and say "
    "how sure you are. If you cannot give concrete details, or the video contains nothing relevant, reply "
    "with exactly the single word {not_visible} and nothing else.\n\n"
    "{context}Question: {question}"
)