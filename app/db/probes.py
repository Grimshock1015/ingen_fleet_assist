from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection


async def check_database(connection: AsyncConnection) -> None:
    if await connection.scalar(text("SELECT 1")) != 1:
        raise RuntimeError("Unexpected database probe response")


async def check_vector_store(connection: AsyncConnection) -> None:
    # Exercise the actual pgvector distance operator, not just the Postgres socket.
    distance = await connection.scalar(text("SELECT '[1,0]'::vector <-> '[0,0]'::vector"))
    if distance != 1.0:
        raise RuntimeError("Unexpected vector distance")
