# Example 7-1, published on host port 5433 instead of the book's 5432: a Homebrew Postgres already
# listens on localhost:5432 on this Mac and would answer in place of the container.
docker run -p 5433:5432  \
	-e POSTGRES_USER=fastapi \
	-e POSTGRES_PASSWORD=mysecretpassword \
	-e POSTGRES_DB=backend_db \
	-e PGDATA=/var/lib/postgresql/data \
  -v "$(pwd)"/dbstorage:/var/lib/postgresql/data \
  postgres:latest