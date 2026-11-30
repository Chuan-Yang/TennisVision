-- One row per uploaded video. Shared library: every signed-in (invited) user can read all
-- sessions. All writes go through the web app's server routes or the analysis worker,
-- both using the service role, so there are no insert/update/delete policies.
create table public.sessions (
  id uuid primary key default gen_random_uuid(),
  title text not null,
  filename text not null,
  size_bytes bigint not null check (size_bytes > 0),
  video_key text not null,
  upload_id text,
  created_by uuid references auth.users (id) on delete set null,
  created_by_email text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  status text not null default 'uploading'
    check (status in ('uploading', 'queued', 'processing', 'done', 'failed')),
  stage text not null default '',
  progress real not null default 0,
  error text,
  worker text,
  claimed_at timestamptz,
  analysis jsonb,
  video_meta jsonb,
  files text[] not null default '{}'
);

create index sessions_status_created_at on public.sessions (status, created_at);
create index sessions_created_at on public.sessions (created_at desc);

alter table public.sessions enable row level security;

create policy "invited users read all sessions"
  on public.sessions for select to authenticated using (true);

create function public.touch_updated_at() returns trigger
language plpgsql as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

create trigger sessions_touch before update on public.sessions
  for each row execute function public.touch_updated_at();

-- Atomically hand the oldest queued session to a worker.
create function public.claim_next_session(worker_name text)
returns setof public.sessions
language sql
security definer
set search_path = public
as $$
  update public.sessions
     set status = 'processing', stage = 'starting', progress = 0, error = null,
         worker = worker_name, claimed_at = now()
   where id = (
     select id from public.sessions
      where status = 'queued'
      order by created_at
      for update skip locked
      limit 1)
  returning *;
$$;

revoke execute on function public.claim_next_session(text) from public, anon, authenticated;
grant execute on function public.claim_next_session(text) to service_role;
