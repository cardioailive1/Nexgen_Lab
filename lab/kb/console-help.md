# Using the NexGen Console

## How do I create an account
Open the Console at /console. On the sign-in screen choose Sign Up (Create Account). Enter your name, your email and a password of at least 6 characters, and pick a plan. Free is $0 and is the easiest way to start. Then press Create Account. You can change plan later.

## Do I need to confirm my email
If email confirmation is on, the account is created but you cannot sign in until you click the confirmation link that is emailed to you. After that, return to /console, choose Sign In, and enter your email and password.

## How do I sign in or log in
Open /console, choose Sign In, enter your email and password and press Sign In.

## I forgot my password or need to reset it
On the sign-in screen, type your email address first, then click Forgot password. A reset link is emailed to you. If it does not arrive, check your spam folder or email support@corverxis.com.

## What do I get on the Free plan
The Free plan costs $0 and includes NexGen Flash with a 14-day free trial. After the trial, upgrade to keep going. The Usage tab shows your plan, your credit balance and your usage allowance.

## What is the Console, how do I use it and what can I do in it
The NexGen Console is where you chat with NexGen models, build agents, make API keys, fine-tune models and see your usage.
The left menu has these tabs. Home and Product show the Corverxis site and product page inside the Console. Chat: ask Flash or Pro, keep sessions, and send images to vision models. Code: the code generator and starter snippets for the NexGen API. Organization: members, environments, sessions, memory, retention and screening. Agents: build agents and deploy them behind a stable name. Usage: your plan, credit balance and usage allowance. Analytics: usage analytics for your organization. Docs: API documentation and guides. API Keys: create and manage API keys for your own applications. Workbench: fine-tune models, deploy endpoints and run evaluations. Terminal: a built-in terminal for running Python and Bash. Live Test: run live requests against Flash and Pro and see the replies. Enterprise: the enterprise applications such as NexChat, NexAgent, NexGenLife and NexGenLegal.

## How do I start chatting
After you sign in, open the Chat tab. Pick a model (Flash or Pro), type your message and send it. Your chats are kept as sessions that you can open again. You can attach images when you use a vision model.

## How do I make my first API call
Open the API Keys tab and create a key. Store it in an environment variable named NEXGEN_API_KEY and never paste it into code or chat. Then use the request builder on the product page at /product#developers, or the Code tab, to get ready-made cURL, JavaScript or Python code. Send it to https://nexgenfrontierlab.com/v1/console/chat/completions with the header x-api-key.

## How do I build an agent
Open the Agents tab. Create an agent with a name, a system prompt and a base model, then deploy it. A deployed agent can be called behind a stable name. Agents can use knowledge bases and tools.

## How do I fine-tune a model
Open the Workbench tab. It lets you fine-tune models, deploy endpoints and run evaluations.

## Where do I see my usage and credits
Open the Usage tab for your plan, credit balance and usage allowance, and the Analytics tab for usage analytics for your organization.

## How do I add team members
Open the Organization tab. It manages members, environments, sessions, memory, retention and screening settings.

## How do I change or upgrade my plan
Plans are Free $0, Pro $20 per month, Max $100 per month and Ultra $200 per month. Online checkout is not connected yet. To change plan, email support@corverxis.com.

## How do I start a project
To start building, create an account and sign in at /console. For a custom project with the Corverxis team, email support@corverxis.com.

## Where is the documentation
Open the Docs tab in the Console for API documentation and guides. The product page at /product also has a request builder and an FAQ.

## I need help
Email support@corverxis.com.

## Case law (CourtListener)
Case-law search is a connector built on CourtListener, the Free Law Project's database of US court records. NexGen Flash, Pro and Ultra can use it to search opinions, dockets, filings and oral arguments, check whether a citation is real, and read a case. It is available on paid plans. NexGen connects to CourtListener for you, so customers do not need a CourtListener account or token. In the Console, open Chat and switch on Case law. In the API, send courtlistener: true in the /v1/chat/completions request. An agent can use it by adding the tool id builtin:courtlistener to its tool_ids. It is also an MCP server at /mcp/courtlistener that any MCP client can use with a NexGen API key. It does not include PACER data, judge data, alerts, bulk analysis or memos. Oral arguments can be searched, but there are no transcripts. It is research help and not legal advice, and results should be checked against the linked source. If it says case-law search is not set up, the server administrator has not added the CourtListener token yet.
