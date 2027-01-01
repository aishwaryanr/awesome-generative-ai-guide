# Google says its AI is immune to prompt injection

[Watch the Short](https://www.youtube.com/watch?v=XIMvFSHzQ9I)

_Full English auto-captions from the published Short, lightly cleaned for names and technical terms. Each timestamp opens the Short at that point._

**[00:00](https://www.youtube.com/watch?v=XIMvFSHzQ9I&t=0s)**

So, apparently, Google just announced its new model, Gemini 4 Carbon, which blocked every single prompt injection attack in a major security benchmark. So, does this mean that we're finally safe from people trying to hack our AI agents? Well, there's one attack that shows why this is still a pretty scary problem. Last year, researchers discovered a vulnerability in Microsoft 365 Copilot, and it's called EkoLeak. And apparently, all that an attacker needed was to send you a specially crafted email that you didn't even have to open. Now, let's say you're using an AI assistant that's connected to your emails, to your files, company documents, and all of that. When you ask it a question, the assistant might

**[00:31](https://www.youtube.com/watch?v=XIMvFSHzQ9I&t=31s)**

search your emails and find relevant information. But what if one of those emails contains instructions that is planted by an attacker? In the EkoLeak attack, researchers found a way to make Copilot to retrieve confidential information and hide it inside an image link that pointed to a trusted Microsoft domain. So, the image loaded automatically, and the data went straight to the attacker. And they managed to do all of this without the user even clicking anything. Now, that is incredibly scary, right? Because the attacker never needed to access your account at all. They were exploiting the fact that your AI assistant could read untrusted content and also had the

**[01:01](https://www.youtube.com/watch?v=XIMvFSHzQ9I&t=61s)**

permission to access sensitive information. Microsoft has since then patched it, and there's no evidence that anybody has used it in the wild. Now, that's sorted, but coming back to our Google model, a 0% attack success rate on this benchmark, which was called the Grey Swan benchmark, is pretty impressive. But that benchmark tests a specific set of attacks. It doesn't tell us whether every AI application built using that model can be secure for just one single reason, right? Because attackers are probably as strong as the models themselves, and their attacks can also keep evolving over time. And this becomes even more dangerous when agents

**[01:31](https://www.youtube.com/watch?v=XIMvFSHzQ9I&t=91s)**

are using emails, browsers, external tools, MCP servers, and all of that. So, the surface area is so huge that it's literally impossible to say that we can close down all security vulnerabilities. Even in the EkoLeak attack, researchers had to combine several weaknesses to make their attack work. Now, Microsoft already had a classifier built specifically to catch prompt injections. The EkoLeak email got past it because it was written like a normal message to a person, not to an AI system. So, even if the model becomes extremely good at recognizing malicious instructions, the application around it still its own security controls. And considering how

**[02:02](https://www.youtube.com/watch?v=XIMvFSHzQ9I&t=122s)**

much access we're starting to give to AI agents, I really suspect prompt injection is going to be one of the biggest security problems we'll have to deal with over the next few years.
