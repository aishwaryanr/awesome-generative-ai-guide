# Why your AI agent costs more after midnight

[Watch the Short](https://www.youtube.com/watch?v=NT-VJ4N0zR4)

_Full English auto-captions from the published Short, lightly cleaned. The final words were checked against the audio._

**[00:00](https://www.youtube.com/watch?v=NT-VJ4N0zR4&t=0s)**

One line in your prompt can double what a request costs. That line is today's date. Now, remember that AI models don't remember your conversation between requests. So, every time you send a message, the app takes the conversation and adds your message at the end and sends it back. And prompt caching saves the server from processing all of that again. [music] It reuses the computation for the conversation that's already been processed and only processes the new information. But a lot of people don't know that this only works if the beginning of the prompt or the prefix is exactly the same as [music] the last

**[00:30](https://www.youtube.com/watch?v=NT-VJ4N0zR4&t=30s)**

time. Which brings us back to the date. So Neuralwatt, an inference provider, looked at what coding agents like OpenCode, Pi, and Kilo Code actually sent on every turn to their AI models. And some of the versions they tested were writing today's [music] date near the top of the system prompt, which is fine all day. But then when midnight hits, the date changes [music] and the prefix is completely broken and it no longer matches. So the server can't reuse the cached computation from that point onward. So the entire conversation gets processed again and model providers

**[01:00](https://www.youtube.com/watch?v=NT-VJ4N0zR4&t=60s)**

charge nearly two or two and a half times more for newer requests as compared to cache requests. So it turns out that users of these apps were actually ending up paying much more because their app was not doing the caching correctly. And remember date isn't the only thing that causes this. They also found that in two other model templates that these apps were using, the reasoning effort setting appeared just eight tokens [music] into the prompt. And switching to a newer effort level could force the whole conversation to be processed again. Adding a tool in the middle of the list could also break the matching prefix. And all of these

**[01:30](https://www.youtube.com/watch?v=NT-VJ4N0zR4&t=90s)**

changes can get super expensive in long sessions. So if you're building agents, make sure you reap the benefits of prompt caching. And the way to do that is to make sure that you don't append anything to the top of your system prompt and break the cache. dates, git status, settings, tool calls, tool descriptions, or anything that changes should go below the existing prompt and not on top of it when you send it to an AI model.
