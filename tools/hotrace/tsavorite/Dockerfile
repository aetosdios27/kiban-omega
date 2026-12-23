FROM mcr.microsoft.com/dotnet/sdk:10.0
# Tsavorite loads libaio.so.1, which Ubuntu calls libaio.so.1t64.
RUN apt-get update -qq && apt-get install -y -qq libaio1t64 && ln -s "$(find /usr/lib -name libaio.so.1t64 | head -1)" /usr/lib/libaio.so.1 && ldconfig
