# AI That Thinks Without Words Is 2x Faster, But There’s a Catch

[Watch the Short](https://www.youtube.com/watch?v=UFKwzXbYrdk)

_Transcribed from the published English audio with Whisper and lightly edited. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=UFKwzXbYrdk&t=0s)**

AI agents are apparently twice as slow just because they think in English. So right now, most reasoning models, they think through problems word by word in English language, even if you ask them a question in any other language. Now that can add up thousands of tokens even before you get an answer. Think about how inefficient that is. So the model takes information it holds as numbers, turns it into words, and then processes those words again to keep reasoning. But researchers thought, what if it didn't have to do that? So essentially, a bunch of researchers from Stanford and Together AI, they recently explored exactly how this problem pans out,

**[00:30](https://www.youtube.com/watch?v=UFKwzXbYrdk&t=30s)**

and they built a special kind of agent called HybridAgent. So it lets AI agents reason directly in their internal numerical representations instead of generating words for every intermediate step. The agent switches back to text when it needs to call a tool or to give an answer. So did it actually work? So apparently in their experiments, the number of generated tokens got cut by up to 55%. And inference was also twice as fast. And estimated decoding cost dropped by about 3.7 times. And across about 11 benchmarks, it performed about 10% better on average than the baselines they tested before.

**[01:00](https://www.youtube.com/watch?v=UFKwzXbYrdk&t=60s)**

So we could be getting faster, cheaper and more capable agents just by changing how they reason, basically by letting them not reason in English. But there's just one problem. Today, developers can read an agent's reasoning to understand why it made a particular decision. But if all of that reasoning happens internally, how do you actually debug it? So in the same paper, the researchers explored ways to translate those internal representations back into approximate English explanations. But they found that those weren't necessarily faithful and they weren't a good record of what was actually happening inside the model. And that is pretty much the trade-off, right?

**[01:30](https://www.youtube.com/watch?v=UFKwzXbYrdk&t=90s)**

We could be moving towards AI agents that reason without expressing every thought in human language, that could make them dramatically faster and cheaper, but it also raises a much harder question for us humans, which is how do we debug and evaluate an agent when we can't understand what's happening inside of it?
