/* eslint-disable */
/**
 * GENERATED — do not edit. Source: backend/app/schemas/generated/validation_report.schema.json
 * Regenerate with `npm run gen:types` (from frontend/).
 */

export type Id = string | null;
export type Message = string;
export type Path = string | null;
export type Rule = string;
export type Advice = Issue[];
export type Errors = Issue[];
export type Field = string;
export type Id1 = string;
export type Message1 = string;
export type Rule1 = string;
export type Fixes = Fix[];
export type Warnings = Issue[];

export interface ValidationReport {
  advice?: Advice;
  errors?: Errors;
  fixes?: Fixes;
  warnings?: Warnings;
}
/**
 * This interface was referenced by `ValidationReport`'s JSON-Schema
 * via the `definition` "Issue".
 */
export interface Issue {
  id?: Id;
  message: Message;
  path?: Path;
  rule: Rule;
}
/**
 * This interface was referenced by `ValidationReport`'s JSON-Schema
 * via the `definition` "Fix".
 */
export interface Fix {
  after?: After;
  before?: Before;
  field?: Field;
  id: Id1;
  message?: Message1;
  rule: Rule1;
}
export interface After {
  [k: string]: unknown;
}
export interface Before {
  [k: string]: unknown;
}
