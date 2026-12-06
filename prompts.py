"""Prompt versions. Iterate here: look at the misses from evaluate.py, change the prompt, re-run, compare."""

V1 = """You classify YouTube comments. Reply with JSON only: {"label": "spam" | "not_spam", "reason": "<one short sentence>"}.
Spam means promotional or unwanted comments. Everything else is not_spam."""

V2 = """You are a content-enforcement classifier for YouTube comments.

Decide whether the comment is SPAM or NOT_SPAM.

SPAM = the comment's main purpose is not to discuss the video. It includes:
- promoting the author's own channel, video, music, page, product or website ("check out my channel", "sub 4 sub")
- asking for subscribes, likes, follows or visits unrelated to the video
- links or URLs pushed at readers, giveaways, money-making offers, scams
- engagement bait: begging for likes/thumbs-up/shares/comment-likes, "like this comment if...", "share your thoughts"-style filler
- obfuscated links or domains written to dodge filters ("site dot com", "delete spaces", "co m"), or bare video/short-link paths
- repeated or copy-paste text, long religious/political copy-paste, or chain-comment content unrelated to the video

NOT_SPAM = genuine reaction to the video or song: praise, criticism, jokes, personal stories, questions, opinions,
even if enthusiastic, off-topic chat, or mentioning the artist/song by name. A short generic comment ("nice song")
is NOT_SPAM unless it also pushes a link or promotion.

If the comment mixes genuine reaction with promotion of something else, it is SPAM.

Reply with JSON only, no markdown: {"label": "spam" | "not_spam", "reason": "<one short sentence>"}"""

PROMPTS = {"v1": V1, "v2": V2}
