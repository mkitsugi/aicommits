import OpenAI, { type ClientOptions } from 'openai';
import type { ChatCompletionMessageParam } from 'openai/resources/chat/completions';
import {
	type TiktokenModel,
	// encoding_for_model,
} from '@dqbd/tiktoken';
import { KnownError } from './error.js';
import type { CommitType } from './config.js';
import { generatePrompt } from './prompt.js';

const createOpenAIClient = (apiKey: string, proxy?: string) => {
	const clientConfig: ClientOptions = {
		apiKey,
	};

	if (proxy) {
		clientConfig.fetchOptions = {
			...clientConfig.fetchOptions,
			// Note: proxy handling would need additional setup in Node.js
		};
	}

	return new OpenAI(clientConfig);
};

const createChatCompletion = async (
	apiKey: string,
	model: string,
	messages: ChatCompletionMessageParam[],
	completions: number,
	timeout: number,
	proxy?: string
) => {
	const client = createOpenAIClient(apiKey, proxy);

	try {
		const completion = await client.chat.completions.create(
			{
				model,
				messages,
				top_p: 1,
				frequency_penalty: 0,
				presence_penalty: 0,
				max_completion_tokens: 200,
				n: completions,
			},
			{
				timeout,
			}
		);

		return completion;
	} catch (error) {
		if (error instanceof OpenAI.APIError) {
			let errorMessage = `OpenAI API Error: ${error.status} - ${error.message}`;

			if (error.status === 500) {
				errorMessage += '\n\nCheck the API status: https://status.openai.com';
			}

			throw new KnownError(errorMessage);
		}

		throw error;
	}
};

const sanitizeMessage = (message: string) =>
	message
		.trim()
		.replace(/[\n\r]/g, '')
		.replace(/(\w)\.$/, '$1');

const deduplicateMessages = (array: string[]) => Array.from(new Set(array));

// const generateStringFromLength = (length: number) => {
// 	let result = '';
// 	const highestTokenChar = 'z';
// 	for (let i = 0; i < length; i += 1) {
// 		result += highestTokenChar;
// 	}
// 	return result;
// };

// const getTokens = (prompt: string, model: TiktokenModel) => {
// 	const encoder = encoding_for_model(model);
// 	const tokens = encoder.encode(prompt).length;
// 	// Free the encoder to avoid possible memory leaks.
// 	encoder.free();
// 	return tokens;
// };

export const generateCommitMessage = async (
	apiKey: string,
	model: TiktokenModel,
	locale: string,
	diff: string,
	completions: number,
	maxLength: number,
	type: CommitType,
	timeout: number,
	proxy?: string
) => {
	try {
		const completion = await createChatCompletion(
			apiKey,
			model,
			[
				{
					role: 'system',
					content: generatePrompt(locale, maxLength, type),
				},
				{
					role: 'user',
					content: diff,
				},
			],
			completions,
			timeout,
			proxy
		);

		return deduplicateMessages(
			completion.choices
				.filter((choice) => choice.message?.content)
				.map((choice) => sanitizeMessage(choice.message!.content!))
		);
	} catch (error) {
		const errorAsAny = error as any;
		if (errorAsAny.code === 'ENOTFOUND') {
			throw new KnownError(
				`Error connecting to ${errorAsAny.hostname} (${errorAsAny.syscall}). Are you connected to the internet?`
			);
		}

		throw errorAsAny;
	}
};
