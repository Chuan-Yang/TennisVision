# Deploying TennisVision (invite-only, online)

```
Browser ──▶ Vercel (Next.js: pages + /api routes) ──▶ Supabase (Auth + Postgres)
   │                         │ presigned URLs
   └── video upload/playback ┴──────────────▶ Cloudflare R2 (videos, exports)
                                                  ▲
Mac worker (tv-worker) ── polls Supabase for queued sessions, downloads from R2,
                          runs the pipeline, writes results to Supabase + R2
```

- **Sign-in:** invite-only. Sign-ups are off; people sign in with a 6-digit code emailed to them. Admins (`ADMIN_EMAILS`) invite and remove people at `/admin`.
- **Library:** shared. Everyone invited sees every session; only the uploader or an admin can delete or re-analyze one.
- **Videos** go straight from the browser to R2 (multipart, presigned URLs) and play back from R2. Video bytes never pass through Vercel or the Mac's network.
- **Analysis** runs on the Mac. It only makes outbound requests, so it needs no tunnel. While the Mac is off, uploads and viewing still work; new sessions wait as "queued".

## 1. Supabase (free plan)

1. Create a project at supabase.com. Note the **Project URL**, the **publishable key** and the **secret key** (Project Settings → API Keys).
2. Push the schema and auth settings from this repo:
   ```bash
   npx supabase@3.1.0 login
   npx supabase@3.1.0 link --project-ref <project-ref>
   npx supabase@3.1.0 db push
   echo "SITE_URL=https://tennisvision-pearl.vercel.app" > supabase/.env
   npx supabase@3.1.0 config push
   ```
   `config push` turns sign-ups off and installs the code and invite email templates (`supabase/templates/`).
3. **Email sending.** Supabase's built-in mailer is for testing: it only delivers to your project's team members, a few emails per hour. To invite anyone else, set up custom SMTP under Authentication → Emails → SMTP Settings. Gmail works: host `smtp.gmail.com`, port 587, your Gmail address, and a Google [app password](https://myaccount.google.com/apppasswords).
4. Create your own account: Authentication → Users → Add user → Create new user, with your email and **Auto Confirm User** ticked. Put the same email in `ADMIN_EMAILS` (step 3).

## 2. Cloudflare R2

1. In the Cloudflare dashboard → R2, create a bucket (the live setup uses `tennis-vision`; `S3_BUCKET` must match). R2 needs a payment method on file; the first ~10 GB/month are free.
2. R2 → Manage API tokens → create a token with **Object Read & Write** on that bucket. Note the access key ID, the secret, and the S3 endpoint `https://<account-id>.r2.cloudflarestorage.com`.
3. Bucket → Settings → CORS policy:
   ```json
   [
     {
       "AllowedOrigins": ["https://tennisvision-pearl.vercel.app", "http://localhost:3000"],
       "AllowedMethods": ["GET", "PUT", "HEAD"],
       "AllowedHeaders": ["*"],
       "ExposeHeaders": ["ETag"],
       "MaxAgeSeconds": 3600
     }
   ]
   ```
   `ExposeHeaders: ETag` is required: the browser reads each part's ETag to finish the upload. With an Admin token you can apply the same policy with `tv-worker --setup-storage <origin>...`.

## 3. Vercel environment variables

Set these for Production (names in `apps/web/.env.example`), then redeploy:

```bash
cd apps/web
npx vercel@68.0.0 env add NEXT_PUBLIC_SUPABASE_URL production
npx vercel@68.0.0 env add NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY production
npx vercel@68.0.0 env add SUPABASE_SECRET_KEY production --sensitive
npx vercel@68.0.0 env add S3_ENDPOINT production
npx vercel@68.0.0 env add S3_REGION production          # auto
npx vercel@68.0.0 env add S3_BUCKET production          # tennisvision
npx vercel@68.0.0 env add S3_ACCESS_KEY_ID production --sensitive
npx vercel@68.0.0 env add S3_SECRET_ACCESS_KEY production --sensitive
npx vercel@68.0.0 env add ADMIN_EMAILS production
npx vercel@68.0.0 deploy --prod
```

`SUPABASE_SECRET_KEY` and the S3 secret are server-only: never give them a `NEXT_PUBLIC_` prefix.

## 4. Worker on the Mac

```bash
cp services/worker/.env.example services/worker/.env   # fill in Supabase + R2 values
chmod 600 services/worker/.env
cd services/worker && mise exec -- uv sync && cd ../..
caffeinate -i mise exec -- uv run --project services/worker tv-worker
```

The worker needs the ball detector weights (`data/models/wasb/…`, see README). If it is stopped mid-analysis, that session goes back to the queue the next time it starts. Uploads abandoned for over 24 hours are cleaned up automatically.

## Local development

Uses Docker for a local Supabase, plus a local S3 emulator (moto):

```bash
npx supabase@3.1.0 start -x edge-runtime,logflare,vector,imgproxy,realtime,storage-api,supavisor
mise exec -- uv run --project services/worker moto_server -H 127.0.0.1 -p 9000
```

Then write `apps/web/.env.development.local` and `services/worker/.env.local-dev` from the `.env.example` files, using the values from `npx supabase@3.1.0 status`, the S3 endpoint `http://127.0.0.1:9000`, region `us-east-1`, and any S3 keys. Next:

- Create the bucket: `tv-worker --env-file services/worker/.env.local-dev --setup-storage http://localhost:3000`.
- Create a user in Studio (http://127.0.0.1:55323), with Auto Confirm ticked.
- Read sign-in emails in Mailpit (http://127.0.0.1:55324).
