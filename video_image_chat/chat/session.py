"""
Chat sessions for video and image inputs. This file only gathers them in one place:

    prompts.py        every prompt text, marker list and fixed message
    text_utils.py     helpers that clean the model's output and check answers
    video_notes.py    writing the notes of a video (time windows, frames, audio pass)
    video_session.py  VideoChatSession: answer from the notes, watch the video again if needed
    image_session.py  ImageChatSession: the image is sent with every turn
"""
from chat.image_session import ImageChatSession
from chat.video_session import VideoChatSession

__all__ = ["ImageChatSession", "VideoChatSession"]
