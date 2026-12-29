import { useField } from "@formisch/svelte";

// Dynamic paths (array indices, restored drafts) do not fit Formisch's
// literal-path generics, so field stores are typed loosely here.
export function field(form: any, path: any): any {
  return useField(() => form, () => ({ path }));
}
