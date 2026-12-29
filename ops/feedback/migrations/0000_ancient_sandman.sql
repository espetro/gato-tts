CREATE TABLE `feedback_events` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`session_id` text NOT NULL,
	`created_at` integer NOT NULL,
	`type` text NOT NULL,
	`at` integer NOT NULL,
	`payload_json` text DEFAULT '{}' NOT NULL,
	FOREIGN KEY (`session_id`) REFERENCES `feedback_sessions`(`id`) ON UPDATE no action ON DELETE cascade
);
--> statement-breakpoint
CREATE TABLE `feedback_items` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`session_id` text NOT NULL,
	`created_at` integer NOT NULL,
	`kind` text NOT NULL,
	`ordinal` integer NOT NULL,
	`clip_id` text,
	`clip_hash` text,
	`voice` text,
	`understood` text,
	`issues_json` text DEFAULT '[]' NOT NULL,
	`comment` text,
	`play_count` integer,
	`completed_playback` integer,
	`response_ms` integer,
	`speed` real,
	`text_length` integer,
	`categories_json` text DEFAULT '[]' NOT NULL,
	`custom_text` text,
	`synthesis_ms` integer,
	`attempted` integer,
	`succeeded` integer,
	FOREIGN KEY (`session_id`) REFERENCES `feedback_sessions`(`id`) ON UPDATE no action ON DELETE cascade
);
--> statement-breakpoint
CREATE TABLE `feedback_sessions` (
	`id` text PRIMARY KEY NOT NULL,
	`created_at` integer NOT NULL,
	`updated_at` integer NOT NULL,
	`lang` text NOT NULL,
	`flow_version` text NOT NULL,
	`speaker_status` text,
	`playback_device` text,
	`tts_use` text,
	`last_use` text,
	`last_use_detail` text,
	`last_tool` text,
	`contact_email` text,
	`wants_panel` integer DEFAULT false NOT NULL,
	`completed` integer DEFAULT false NOT NULL,
	`user_agent` text,
	`cf_country` text
);
