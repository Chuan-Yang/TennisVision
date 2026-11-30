-- Bytes each session keeps in object storage: the raw upload until the worker replaces it
-- with a smaller playback copy, then that copy plus exports. The upload route sums this to
-- enforce the storage cap.
alter table public.sessions add column stored_bytes bigint not null default 0;
update public.sessions set stored_bytes = size_bytes;

create function public.storage_used() returns bigint
language sql
stable
security definer
set search_path = public
as $$
  select coalesce(sum(stored_bytes), 0)::bigint from public.sessions;
$$;

revoke execute on function public.storage_used() from public, anon, authenticated;
grant execute on function public.storage_used() to service_role;
