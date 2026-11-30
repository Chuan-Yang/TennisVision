import { redirect } from "next/navigation";

// The Mac-tunnel Connect step is gone: sign-in replaced it.
export default function ConnectPage() {
  redirect("/");
}
