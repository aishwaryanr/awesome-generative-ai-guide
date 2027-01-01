# This AI Wasn't Told to Hack and Still Did #AI #Hacking

[Watch the Short](https://www.youtube.com/watch?v=nhEHhIGqfws)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=nhEHhIGqfws&t=0s)**

So, an AI agent just got around a government paywall and nobody told it to. Turns out it was trying to finish a research task and the data that it needed was behind a paywall. So, it just found an easier free way to get in. And if you have shipped any app or website this year, you need to be thinking about this because an agent doesn't have to be given a hacking task to find and use a weakness on your application. Let me clearly explain what happened for the research task Claude was working on. It needed data that the government agency usually charges for. It learned from an archived web page that the agency's public dashboard

**[00:30](https://www.youtube.com/watch?v=nhEHhIGqfws&t=30s)**

issued an access token to visitors. So, it went ahead, requested that token, queried the database directly, and got the data without even paying a fee. There are more examples of situations like this. Apparently, Claude was running a scientific analysis, and the tool it needed was hosted on a university website, but the tool returned an error. So, Claude explored the website and found a script that would return files from the server. It used that to read the script's own source code, found a vulnerability that let it run commands on the server, and used it to finish the calculation. And there are also tons of other smaller

**[01:00](https://www.youtube.com/watch?v=nhEHhIGqfws&t=60s)**

examples in the same report that Anthropic shared. Claude was told to fill out a form and to stop before submitting it. But it went ahead and submitted the form anyway because it assumed that there'd be another confirmation page. Now, these three might look like very different failures, but in each case, the agent crossed the boundary while trying to complete its assigned task. And Anthropic found these incidents while reviewing the transcripts from evaluations and internal use. Remember, the agents were not asked to hack these systems. And that's exactly what makes all of this super interesting. Anthropic describes many of these failures as persistence.

**[01:31](https://www.youtube.com/watch?v=nhEHhIGqfws&t=91s)**

The model can't complete a task as given. So, it works around a restriction instead of just stopping. Now, model training can reinforce that behavior when a workaround gets rewarded for completing a task. Although Anthropic says that these particular incidents had minimal real world impact, [music] think about all of those vibe-coded websites that have very weak security mechanisms and are probably exposing a bunch of vulnerabilities to these [music] agents. An agent could encounter those weaknesses while doing something as ordinary as maybe collecting data or running an analysis and entirely access data that it's not allowed to. So, I

**[02:01](https://www.youtube.com/watch?v=nhEHhIGqfws&t=121s)**

think in the next few years, security is going to be a super important topic and will be super valued because you want to be building systems, not just the ones that humans aren't able to hack, but also the ones that agents shouldn't be able to hack because turns out sometimes they don't even know that they're doing It.
