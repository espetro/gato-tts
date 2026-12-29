CREATE TABLE `feedback_drafts` (
	`id` text PRIMARY KEY NOT NULL,
	`respondent_id` text NOT NULL,
	`lang` text NOT NULL,
	`session_id` text NOT NULL,
	`step` text,
	`clip_index` integer,
	`state_json` text NOT NULL,
	`created_at` integer NOT NULL,
	`updated_at` integer NOT NULL,
	`submitted_at` integer
);
--> statement-breakpoint
CREATE UNIQUE INDEX `feedback_drafts_respondent_lang` ON `feedback_drafts` (`respondent_id`,`lang`);--> statement-breakpoint
ALTER TABLE `feedback_sessions` ADD `respondent_id` text;--> statement-breakpoint
CREATE UNIQUE INDEX `feedback_sessions_respondent_lang` ON `feedback_sessions` (`respondent_id`,`lang`);