CREATE ROLE :"agent_user" LOGIN;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO :"agent_user";
