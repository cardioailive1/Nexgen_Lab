# NexGen Console quick answers

## What is NexGen
NexGen is a family of fine-tuned models by Corverxis Technologies: NexGen Flash, NexGen Pro and NexGen Ultra. A safety layer screens every request. NexGen Flash, Pro and Ultra are fine-tunes of open-weight base models and are not proprietary Corverxis models. Axiom is the only Corverxis proprietary model series: its own multimodal mixture-of-experts design, trained from scratch.

## Which models can I use today
Flash and Pro are available in the Console. NexGen Ultra hosting is coming soon. The Max and Ultra plans include Ultra when it launches.

## Axiom series
Axiom Seed is a 1B proof model trained on demo data only. Axiom Core and Axiom Apex are designs that have not been trained yet. Axiom Zenith (the 1.8 trillion parameter model) is in development and has not been trained yet.

## Plans and prices overview
There are four plans: Free $0, Pro $20 per month ($18 per month billed annually), Max $100 per month and Ultra $200 per month. Checkout is not connected yet. To change plan today, email support@corverxis.com.

## Free plan
The Free plan costs $0. It includes NexGen Flash and a 14-day free trial, then you upgrade to keep going. About 40K Flash tokens per 5 hours and 200K per week, 10 requests per minute, replies up to 1,024 tokens, community support.

## Pro plan
The Pro plan costs $20 per month, or $18 per month billed annually. It includes the Flash and Pro models, about 400K Flash or 133K Pro tokens per 5 hours, 30 requests per minute, replies up to 4,096 tokens, API access paid with credits, agents, memory and documents, and email support.

## Max plan
The Max plan costs $100 per month. It gives 5 times the usage of Pro, a $100 API credit included each month, higher rate limits and priority support. Ultra models are included when they launch.

## Ultra plan
The Ultra plan costs $200 per month. It gives 10 times the usage of Pro (weekly limit only), a $200 API credit included each month, the highest rate limits, and priority queue and support. Ultra models are included when they launch.

## How do I get an API key
Open the Console at /console, sign in, go to the API Keys tab and create a key. Copy it once and store it in an environment variable named NEXGEN_API_KEY. Never put a key in code or paste it into chat.

## How do I make an API request
Send a POST request to https://nexgenfrontierlab.com/v1/console/chat/completions with the header x-api-key set to your key. The JSON body has model (nexgen-pro-v1 or nexgen-flash-v1), an optional system prompt, max_tokens, and messages, each with a role and content. The reply text is in choices[0].message.content. The product page has a request builder that writes cURL, JavaScript and Python code for you.

## Which tabs are in the Console
Chat, Code, Organization, Agents, Usage, Analytics, Docs, API Keys, Workbench, Terminal, Live Test and Enterprise, plus Home and Product tabs.

## Enterprise applications
Enterprise applications include NexChat Enterprise, NexAgent Studio, NexCloud, NexGen Study, NexGenLife, NexGenLegal and NexGen Finance. Open the Enterprise tab in the Console to launch them.

## Safety
Requests are screened before they are answered. Prompt-injection text in documents is wrapped as untrusted. Personal data can be masked. Agent actions can require approval. Each organization is isolated. PROOF is a 17-case safety regression suite in the Frontier Lab. Not everything is finished; the product page lists what is not.

## Contact
For sales, support or enterprise questions email support@corverxis.com.

## Fine-tuning and the Workbench
The Workbench tab in the Console lets you fine-tune models, deploy endpoints and run evaluations. Fine-tuned NexGen tiers are LoRA fine-tunes of open-weight base models.

## PROOF
PROOF is the Performance Reliability and Output Oversight Framework. It is a 17-case safety regression suite that runs in the Frontier Lab.

## Frontier Lab
The Frontier Lab is where Corverxis builds and tests its models. It has 21 modules covering data collection and processing, training jobs, test chat, experiments, pipelines, retrieval, agents, observability and team tools. The Lab is a staff tool, separate from the customer Console.

## Industries
Corverxis builds AI models and enterprise applications for every vertical, including healthcare, industrial automation, software engineering, telecommunications, cloud infrastructure, HR, government and enterprise AI strategy.

## Compliance and certifications
This guide does not state any compliance certification. For questions about HIPAA, SOC 2, data residency or security reviews, email support@corverxis.com.

## Account problems
To reset a password, use Forgot password on the Console sign-in screen. For any other account problem, email support@corverxis.com.
