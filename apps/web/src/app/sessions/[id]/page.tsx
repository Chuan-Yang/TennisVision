import SessionView from "@/components/SessionView";

export default async function SessionPage(props: PageProps<"/sessions/[id]">) {
  const { id } = await props.params;
  return <SessionView id={id} />;
}
